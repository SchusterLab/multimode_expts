Status: current (2026-12-17). Stream A of the labdev-native rebuild (`docs/labdev/rebuild.md`, decision 1). Branch `labdev-guan/fit-contract`.

# The fitting contract

One way to write an estimator, used by every qubit-only estimator, the trust rules of the Experiments and autocal's checks. No fit parameter is read by its position.

## The contract (`fitting/contract.py`)

An estimator is a pure function `fit_<thing>(x, y, **known) -> dict`. The result is a flat dict:

| Key | Meaning |
|---|---|
| `ok`, `reason` | The fit converged with finite values and errors. `reason` says why not; it is empty when `ok`. |
| `rule` | The name of the estimator, for messages. |
| `<name>`, `<name>_err` | Named physics values and their standard errors (floats). labdev indexes every float of a run's result into its `quantities` table. |
| `model` | The name of the model curve in `fitting/models.py` (`exp_decay`, `decaysin`, `gaussdecaysin`, `lorentzian`, `hanger`, `gaussian` ...). `''` when there is no curve. |
| `snr` | Feature amplitude / rms of the fit residuals. |
| `chi2_red` | Residual variance / white-noise variance of the data (from second differences). About 1 when the model describes the data down to the noise. |
| `n_points` | The number of fitted points. |

The model parameters have physics names (`T1`, `f0`, `freq`, `pi_gain` ...). So the result holds everything a figure needs: `contract.curve(result, x)` draws the fit. Each estimator declares its keys as a `TypedDict` (for example `T1Fit`), so the language server knows them.

Rules:

- An estimator never raises on bad data (NaN, too few points, flat data, a failed fit). It returns `ok` False and a reason.
- An estimator never imports labdev.
- The fit is lmfit with named parameters (`contract.fit_model`): Levenberg-Marquardt without bounds, trust-region reflective with bounds, the same choice and limits as scipy's `curve_fit`. Several starts; the lowest residual wins. The errors are scaled by the reduced chi-square, as `curve_fit` does. A start that does not converge is skipped.
- A derived value gets its error by linear propagation through the covariance (`Fit.propagate`).

## Fit and check are separate

A check reads the fit dict and the data shape and returns the reason of the first failed test (`''` when all pass): `check_<thing>(fit, ...)`. The limits are arguments. Each theme has named limit sets: `TRUST` (the trust rule of the Experiment) and `AUTOCAL` (the limits of autocal's steps). `assess_<thing>(x, y, ...)` = fit, then check with the trust limits; `contract.judge` combines the two. The Experiments' `analyze()` and `tools/trust_replay.py` call `assess_<thing>`; autocal calls `fit_<thing>` and `experiments/autocal/_checks.py`, which applies the same check functions with the `AUTOCAL` limits and returns autocal's `(ok, info)`.

## How to write an estimator

```python
class LineFit(Estimate, total=False):      # 1. the keys
    f0: float
    f0_err: float
    ...

def fit_lorentzian(f, y, *, drop_ends=True) -> LineFit:
    x, yy, why = finite_xy(f, y, min_points=8)          # 2. data in, or a reason
    if why:
        return failed(LineFit, "Lorentzian line", why)
    fit, why = fit_model("lorentzian", x, yy, starts)    # 3. lmfit, named parameters, several starts
    if fit is None:
        return failed(LineFit, "Lorentzian line", why)
    return from_fit(LineFit, "Lorentzian line", fit, x, yy, amp=fit.values["height"])   # 4. values, errors, snr, chi2_red
```

Then write the check (`check_line(fit, x, y, **limits) -> reason`) and test both: known truth on synthetic data, the error bars by the pull spread over noise seeds (`tests/test_fit_contract.py`), the failure cases with their reasons, and real-run pins (`tests/test_trust_replay.py`, `tests/test_trust_autocal.py`).

## Estimators on the contract

| Theme | Estimator | Check, limit sets | Callers |
|---|---|---|---|
| `fitting/decay.py` | `fit_t1` (one T1 model: offset + amp exp(-t/T1), free offset; also the parity model of the cavity T1) | `check_t1`; autocal passes no error limit | `T1Experiment`, `CavityModeT1Experiment`, autocal `qubit.t1_ge` / `t1_ef` (was `fitexp` with a degenerate time offset) |
| `fitting/rabi.py` | `fit_amplitude_rabi`, `fit_length_rabi` (pi and pi/2 with errors, points per period, swap depth) | `check_rabi`; `AMPLITUDE_TRUST`, `LENGTH_TRUST`, `AUTOCAL` | `AmplitudeRabiFitting` / `AmplitudeRabiExperiment`, `LengthRabiExperiment`, `LengthRabiGeneralF0g1Experiment`, autocal amplitude Rabi (qubit, ladder), length Rabi (ladder), parity revival (manipulate), swap Rabi (storage) |
| `fitting/ramsey.py` | `fit_ramsey` (exp and Gaussian envelopes), `fit_echo` (exp only, T2E) | `check_ramsey`; `TRUST`, `DISPLACEMENT_RAMSEY_TRUST`, `AUTOCAL` | `RamseyFitting` / `RamseyExperiment` (ge and ef), `RamseyEchoExperiment`, the cavity Ramseys (through `RamseyFitting`), autocal Ramsey steps (qubit, ladder, manipulate) |
| `fitting/spectroscopy.py` | `fit_lorentzian` (with the starts of autocal's old `fit_line`), `fit_resonator` (hanger) | `check_line` (unresolved narrow line judged by its centre; fit on the visible feature); `LORENTZIAN_TRUST`, `RESONATOR_TRUST`, `AUTOCAL` | `PulseProbeSpectroscopyExperiment`, `PulseProbeEFSpectroscopyExperiment`, `PulseProbeF0g1SpectroscopyExperiment`, `ResonatorSpectroscopyExperiment`, autocal spectroscopy steps (qubit, ladder, manipulate, storage) |
| `fitting/single_shot.py` | `fit_single_shot` (no fit: blob centres, threshold, fidelity, binomial errors) | `check_single_shot`; `TRUST`, `AUTOCAL_FIRST`, `AUTOCAL_FINAL` | `HistogramExperiment`, autocal `readout.single_shot` and `qubit.single_shot_final` |
| `fitting/error_amplification.py` | `ea_product`, `fit_error_amplification` (Gaussian product peak, periodic option, first-point spike guard) | `check_error_amplification` (with `edge_only`), `ea_baseline` | `ErrorAmplificationExperiment`, autocal EA steps (ladder pi gain and frequency, storage, Floquet, the phase matrix) |

Shared pieces: `fitting/models.py` (model curves), `fitting/oscillation.py` (the decaying-sine fit and its guesses), `fitting/quality.py` (check helpers: `inside`, `snr`, `noise_sigma`, `first_failure`).

## Equivalence

- The trust verdicts on all 72 stored runs of `tests/data/trust_rules/` (48 trust-rule runs, 24 autocal runs): no verdict changed; all pins hold. Value changes: the swap depth and snr of a length Rabi now use the amplitude at the first point (the old fit had a free, degenerate decay origin, so its amplitude was not defined; c554t depth 0.96 -> 0.87, c3tf8.8 0.93 -> 1.01, no verdict near the 0.6 limit moved); unresolved Ramsey decays (1e7 us) move within their degenerate range; the hanger f0 error of ccy4h 0.033 -> 0.041 MHz. Details and the comparison script: `docs/log/2026-12-17_fitting-contract.md`.
- autocal: its checks keep their tests with the `AUTOCAL` limits; `tests/test_autocal.py` and `tests/test_autocal_floquet_walk.py` were rewritten on the fit dicts with the same scenarios and the same expected decisions. The one T1 model gives the same T1 on the stored T1 runs as autocal's `fitexp` (c5g5v 214.9 us, cy5qj.4 22.4 us on its I channel); see the figure in the log.
- Synthetic truth: every estimator recovers known values, and the pull spread over 40 noise seeds is 0.7-1.4 (`tests/test_fit_contract.py`). Exception, found here: the hanger's f0 error is conservative (pull spread 0.67, the same as `curve_fit` started at the truth gives).

## Left for M1, storage and later

- `fitting/fitting.py` keeps the positional fits that M1, storage, qsim and dual-rail Experiments still call (`fitexp`, `fitlor`, `fitdecaysin`, `fitgaussdecaysin`, `fithanger`, `fitgaussian`, `fitsin`); 14 dead ones were deleted. `fitting/fit_utils.py` is a positional view of `fitting/oscillation.py` for those callers.
- `LengthRabiFitting`, `Spectroscopy`, `ChevronFitting` (fit_display_classes) are M1/storage classes and unchanged.
- Positional copies kept for unmigrated readers (each goes when its reader moves): `RamseyFitting` and `AmplitudeRabiFitting` write `fit_<ch>` / `fit_err_<ch>` (`oscillation.positional`, diagonal covariance) for the cavity Ramseys, the qsim flux-excursion Experiment and notebooks; `ErrorAmplificationExperiment` writes `fit_avgi` / `fit_prod_avgi_err`. The qubit Experiments themselves read only named results.
- `fit_phase_fringe` (cavity-mode Ramsey phase sweep) is linear least squares with its own keys, not yet on the contract. `SidebandStarkAmplificationExperiment` (qsim) still fits with `fitgaussian`; autocal's phase-matrix step refits its product with `fit_error_amplification`.
- `AmplitudeRabiEFExperiment` (`fitsin`, no autocal use) and `ramsey_ef.py` (no port) are not moved.
- Dave's `fitting/readout_efficiency.py`: physics and keys unchanged.
- Reasons are still text; autocal's recovery rules match phrases (`_core.EDGE`, `NOISE`, extended for the new messages, with a test). Reason enums belong to stream D (`node.py`).
