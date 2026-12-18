Status: current (2026-12-18). Stream A of the labdev-native rebuild (`docs/labdev/rebuild.md`, decision 1), branch `labdev-guan/fit-contract`; the M1 estimators: stream F, branch `labdev-guan/m1-fits` (records: `docs/log/2026-12-17_fitting-contract.md`, `docs/log/2026-12-18_m1-fits.md`).

# The fitting contract

One way to write an estimator, used by every qubit-only and M1 estimator, the trust rules of the Experiments and autocal's checks. No fit parameter is read by its position.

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

M1 (phase 2, stream F):

| Theme | Estimator | Check, limit sets | Callers |
|---|---|---|---|
| `fitting/chevron.py` | `fit_chevron` (each row a decaying sine; the rates of the rows with contrast fitted with the generalised Rabi rate sqrt(rabi^2 + (f - f0)^2): f0, rabi, pi_length with errors; `best_contrast_freq`, the old `ChevronFitting` rule, to compare) | `check_chevron`; `AUTOCAL_LADDER`, `AUTOCAL_STORAGE`, `TRUST` | `LengthRabiGeneralF0g1Experiment` (2D), autocal `ladder.f*-g*.chevron` |
| `fitting/rabi.py` | `fit_length_rabi` (already on the contract: swap rate `freq`, pi length, depth) | `check_rabi`; `LENGTH_TRUST` | `LengthRabiGeneralF0g1Experiment` (1D), autocal `ladder.*.lenrabi` |
| `fitting/error_amplification.py` | `ea_success`, `fit_n1_map` (per row a Gaussian; median of the row centres, spread) | `check_n1_map`; `N1_AUTOCAL`, `N1_TRUST` | `ErrorAmplification2DExperiment` (N = 1), autocal `ladder.*.n1_map` |
| `fitting/parity.py` | `fit_parity_revival` (revival time = the first extremum opposite to the start, chi = the fringe frequency) | `check_rabi`; `REVIVAL_AUTOCAL`, `REVIVAL_TRUST` | `ParityDelayExperiment`, autocal `manipulate.revival_time` |
| `fitting/parity.py` | `fit_vacuum_width` (gain_to_alpha and contrast, offset fixed at 0; a second fit with a free offset) | `check_vacuum_width`; `VACUUM_AUTOCAL`, `VACUUM_TRUST` | `ParityGainExperiment`, autocal `manipulate.gain_to_alpha` |
| `fitting/spectroscopy.py` | `fit_lorentzian` (the M1 line of the parity spectroscopy) | `check_line`; `LORENTZIAN_TRUST`, `AUTOCAL` | `ParityFreqExperiment`, `PulseProbeF0g1SpectroscopyExperiment`, autocal `manipulate.parity_freq`, `ladder.*.qspec` |
| `fitting/ramsey.py` | `fit_ramsey` (cavity Ramseys), `ramsey_shift` (chi: qubit in e against g; Stark shift: drive on against off), `fit_phase_fringe` (now on the contract, model `cos_fringe`) | `check_ramsey`, `check_phase_fringe`; `TRUST`, `DISPLACEMENT_RAMSEY_TRUST`, `PHASE_FRINGE_TRUST`, `AUTOCAL` | `CavityRamseyExperiment` (new trust rule), `CavityModeRamseyExperiment` (wait and phase sweeps), `CavityDisplacementRamseyExperiment`, the Stark cavity Ramseys, autocal `manipulate.cavity_ramsey` |
| `fitting/decay.py` | `fit_t1` (M1 T1: `CavityModeT1Experiment`, `T1CavityExperiment`), `fit_t1_ef` (two exponentials, T1_ge fixed) | `check_t1` | `T1CavityExperiment` (new trust rule); `fit_t1_ef`: no caller yet (stream G or a later step wires the qubit `t1_ef` node) |
| `fitting/cavity_kerr.py` | `fit_kerr_ramsey` (keys `KerrFit`, with `rule`, `model`, `n_points`; ok = the fit converged) | `check_kerr_ramsey` (chi2, snr, bounds, rival minimum, K resolved); `TRUST`; `assess_kerr_ramsey` | the Kerr gain sweeps (`experiments/cavity_kerr_analysis.py`) |

Models added to `fitting/models.py`: `rabi_rate`, `vacuum_parity`, `exp_decay2`.

Shared pieces: `fitting/models.py` (model curves), `fitting/oscillation.py` (the decaying-sine fit and its guesses), `fitting/quality.py` (check helpers: `inside`, `snr`, `noise_sigma`, `first_failure`).

## Equivalence

- The trust verdicts on all 72 stored runs of `tests/data/trust_rules/` (48 trust-rule runs, 24 autocal runs): no verdict changed; all pins hold. Value changes: the swap depth and snr of a length Rabi now use the amplitude at the first point (the old fit had a free, degenerate decay origin, so its amplitude was not defined; c554t depth 0.96 -> 0.87, c3tf8.8 0.93 -> 1.01, no verdict near the 0.6 limit moved); unresolved Ramsey decays (1e7 us) move within their degenerate range; the hanger f0 error of ccy4h 0.033 -> 0.041 MHz. Details and the comparison script: `docs/log/2026-12-17_fitting-contract.md`.
- autocal: its checks keep their tests with the `AUTOCAL` limits; `tests/test_autocal.py` and `tests/test_autocal_floquet_walk.py` were rewritten on the fit dicts with the same scenarios and the same expected decisions. The one T1 model gives the same T1 on the stored T1 runs as autocal's `fitexp` (c5g5v 214.9 us, cy5qj.4 22.4 us on its I channel); see the figure in the log.
- M1 (`docs/log/2026-12-18_m1-fits.md`, `tests/test_m1_fits.py` on the 42 stored M1 autocal runs of 12-11 to 12-13 and the 4 ef T1 runs of 12-17): the N = 1 map, parity revival, parity frequency, cavity Ramsey and gain to alpha give autocal's values (to 1e-4 relative) and decisions. The ladder chevron writes f0 of the rate fit instead of the row of largest contrast (0.02-0.57 MHz apart; f0 is nearer the N = 1 map of the same run on all 7 runs that have one); one decision changed, as a fix: c2e3v.11 (0.40 mA f2-g3, resonance near the window edge) is now accepted (f0 1996.18 MHz; autocal refused it and accepted the retry of the same window).
- Synthetic truth: every estimator recovers known values, and the pull spread over 40 noise seeds is 0.7-1.4 (`tests/test_fit_contract.py`, `tests/test_m1_fits.py`). Exception, found here: the hanger's f0 error is conservative (pull spread 0.67, the same as `curve_fit` started at the truth gives).

## Left for storage and later

- `fitting/fitting.py` keeps the positional fits that storage, qsim, dual-rail and other Experiments still call (`fitexp`, `fitlor`, `fitdecaysin`, `fitgaussdecaysin`, `fithanger`, `fitgaussian`, `fitsin`); 14 dead ones were deleted. `fitting/fit_utils.py` is a positional view of `fitting/oscillation.py` for those callers (qsim). No M1 Experiment calls them any more.
- `LengthRabiFitting`, `Spectroscopy`, `ChevronFitting` (fit_display_classes) stay for storage (`SidebandGeneralExperiment`), qsim and the notebooks of guan and jonginn; no M1 Experiment uses them.
- Positional copies kept for readers outside M1 (each goes when its reader moves): `RamseyFitting.analyze` and `AmplitudeRabiFitting.analyze` write `fit_<ch>` / `fit_err_<ch>` (`oscillation.positional`) for notebooks (guan `20261125_m1_drift.py`, `20261125_m1_monitor.py`, `20261126_m2_bringup.py`; jonginn `single_qubit_manualcalibrate.py`, `Autocalibrate.py`); `RamseyFitting.display` reads named results now. `ErrorAmplificationExperiment` writes `fit_avgi` / `fit_prod_avgi_err` for the Floquet autocal readers and notebooks. `PulseProbeF0g1SpectroscopyExperiment.analyze` still writes `Spectroscopy`'s positional `fit_<ch>` for notebooks; its display and trust rule read the named result.
- Storage: `experiments/autocal/_storage.chevron_fit` is the same method as `fitting.chevron.fit_chevron` (its reference); the storage stream replaces it (limits `chevron.AUTOCAL_STORAGE`, start level checked) and moves `SidebandGeneralExperiment` off `ChevronFitting`. `SidebandStarkAmplificationExperiment` (qsim) still fits with `fitgaussian`; autocal's phase-matrix step refits its product with `fit_error_amplification`.
- `AmplitudeRabiEFExperiment` (`fitsin`, no autocal use) and `ramsey_ef.py` (no port) are not moved.
- Dave's `fitting/readout_efficiency.py`: physics and keys unchanged.
- Reasons are still text; autocal's recovery rules match phrases (`_core.EDGE`, `NOISE`, extended for the new messages, with a test). Reason enums belong to stream D (`node.py`).
