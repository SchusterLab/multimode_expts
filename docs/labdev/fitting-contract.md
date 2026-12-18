Status: current (2026-12-18). Stream A of the labdev-native rebuild (`docs/labdev/rebuild.md`, decision 1), branch `labdev-guan/fit-contract`; the M1 estimators: stream F, branch `labdev-guan/m1-fits` ; the storage, Floquet and acceptance estimators: stream I, branch `labdev-guan/storage-fits` (records: `docs/log/2026-12-17_fitting-contract.md`, `docs/log/2026-12-18_m1-fits.md`, `docs/log/2026-12-18_storage-fits.md`).

# The fitting contract

One way to write an estimator, used by every qubit-only, M1 and storage estimator, the trust rules of the Experiments and autocal's checks. No fit parameter is read by its position.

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

A check reads the fit dict and the data shape and returns the reason of the first failed test (`''` when all pass): `check_<thing>(fit, ...)`. The limits are arguments. Each theme has named limit sets: `TRUST` (the trust rule of the Experiment) and `AUTOCAL` (the limits of autocal's steps). `assess_<thing>(x, y, ...)` = fit, then check with the trust limits; `contract.judge` combines the two. The Experiments' `analyze()` and `tools/trust_replay.py` call `assess_<thing>`; the calibration nodes (`mmlab/calib`) call `fit_<thing>` and the same check functions with the `AUTOCAL` limits, and map the reason code to a node verdict (`experiments/autocal/_checks.py` did this for the old autocal until 12-18).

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

Storage, Floquet and acceptance (phase 3, stream I):

| Theme | Estimator | Check, limit sets | Callers |
|---|---|---|---|
| `fitting/chevron.py` | `fit_chevron` with `STORAGE_FIT` (rows from half a period, 0.15 of the largest contrast: slow storage swaps keep their resonant rows) | `check_chevron` (adds: rows on both sides of f0, the row step against the rate); `AUTOCAL_STORAGE`, `TRUST_STORAGE`; `next_window_center` (the centre for a repeat when only the window is wrong) | autocal `storage.*.chevron`, `SidebandGeneralExperiment` (2D) |
| `fitting/rabi.py` | `fit_length_rabi` (now with `start_high`) | `check_rabi` (adds `start_high`); `SWAP_AUTOCAL`, `LENGTH_TRUST` | autocal `storage.*.len_rabi`, `storage_rabi.*`, `SidebandGeneralExperiment` (1D) |
| `fitting/storage.py` | `fit_swap_ea` (product peak with the spike guard, product median, mirror centre and its quality, sharp peak) | `check_swap_ea` (returns the value too: the coarse frequency step falls back to the mirror centre, now only for a symmetric pattern); `SWAP_EA_AUTOCAL` | autocal `storage.*.ea_*` |
| `fitting/storage.py` | `fit_error_amplification` (the Floquet pi/N pulse, the phase matrix with `periodic`) | `check_floquet_ea` (`FLOQUET_EA_AUTOCAL`, the 11-07 rule), `check_stark_phase` (`STARK_AUTOCAL` coarse / fine, `STARK_TRUST`), `check_swap_converged` (`CONVERGED_AUTOCAL`) | autocal `floquet.*`, `storage.*.converged`, `SidebandStarkAmplificationExperiment`; `ErrorAmplificationExperiment` (trust: `error_amplification.TRUST`) |
| `fitting/walk.py` | `fit_readout_confusion` (readout fidelity per photon number, worst read step, condition), `fit_walk` (the pass-rule numbers and the photon-distribution fidelity) | `check_readout_confusion` (`CONFUSION_AUTOCAL`), `check_walk` (`WALK_AUTOCAL`) | autocal `acceptance.*` |
| `fitting/spectroscopy.py`, `decay.py`, `ramsey.py` | `fit_lorentzian`, `fit_t1`, `fit_ramsey` | `LORENTZIAN_TRUST`, `check_t1`, `TRUST` | `FluxSpectroscopyF0g1Experiment`, `SidebandT1GeneralExperiment`, `QsimCavityT2Experiment` (new trust rules) |

Seed rules (pure functions, stream J makes them nodes): `theory/storage_seeds.py` (swap frequency from a reference table or from the M1 shift, from the spectroscopy line; the shift model and the rate linear in gain; chevron and length Rabi windows; Floquet gain and frequency). Figures of named results: `fitting/display.py` (`show_fit`, `show_chevron`).

Shared pieces: `fitting/models.py` (model curves), `fitting/oscillation.py` (the decaying-sine fit and its guesses), `fitting/quality.py` (check helpers: `inside`, `snr`, `noise_sigma`, `first_failure`).

## Equivalence

- The trust verdicts on all 72 stored runs of `tests/data/trust_rules/` (48 trust-rule runs, 24 autocal runs): no verdict changed; all pins hold. Value changes: the swap depth and snr of a length Rabi now use the amplitude at the first point (the old fit had a free, degenerate decay origin, so its amplitude was not defined; c554t depth 0.96 -> 0.87, c3tf8.8 0.93 -> 1.01, no verdict near the 0.6 limit moved); unresolved Ramsey decays (1e7 us) move within their degenerate range; the hanger f0 error of ccy4h 0.033 -> 0.041 MHz. Details and the comparison script: `docs/log/2026-12-17_fitting-contract.md`.
- autocal: its checks keep their tests with the `AUTOCAL` limits; `tests/test_autocal.py` and `tests/test_autocal_floquet_walk.py` were rewritten on the fit dicts with the same scenarios and the same expected decisions. The one T1 model gives the same T1 on the stored T1 runs as autocal's `fitexp` (c5g5v 214.9 us, cy5qj.4 22.4 us on its I channel); see the figure in the log.
- M1 (`docs/log/2026-12-18_m1-fits.md`, `tests/test_m1_fits.py` on the 42 stored M1 autocal runs of 12-11 to 12-13 and the 4 ef T1 runs of 12-17): the N = 1 map, parity revival, parity frequency, cavity Ramsey and gain to alpha give autocal's values (to 1e-4 relative) and decisions. The ladder chevron writes f0 of the rate fit instead of the row of largest contrast (0.02-0.57 MHz apart; f0 is nearer the N = 1 map of the same run on all 7 runs that have one); one decision changed, as a fix: c2e3v.11 (0.40 mA f2-g3, resonance near the window edge) is now accepted (f0 1996.18 MHz; autocal refused it and accepted the retry of the same window).
- Storage (`docs/log/2026-12-18_storage-fits.md`, `tests/test_storage_fits.py` on all 419 stored storage, Floquet and acceptance autocal runs of 12-11 to 12-14): the decision, the written value and the window move of labdev 693ae77 on every run; the storage chevron f0 moves by 0.2-4.8 kHz (the contract's row fit). The mirror-centre fallback needs a symmetric pattern now (finding 17; no stored decision changes).
- Synthetic truth: every estimator recovers known values, and the pull spread over 40 noise seeds is 0.7-1.4 (`tests/test_fit_contract.py`, `tests/test_m1_fits.py`). Exception, found here: the hanger's f0 error is conservative (pull spread 0.67, the same as `curve_fit` started at the truth gives).

## Left for later

- `fitting/fitting.py` keeps the positional fits that qsim, dual-rail and other Experiments still call (`fitexp`, `fitlor`, `fitdecaysin`, `fitgaussdecaysin`, `fithanger`, `fitgaussian`, `fitsin`). No M1 or storage autocal step and none of the storage Experiments above calls them. `fitting/fit_utils.py` is deleted.
- `ChevronFitting` stays: `FloquetGainChevronExperiment` (a gain chevron: its rows are not sines off resonance, so the rate fit does not apply; it needs its own estimator), `sequential_experiment_classes.perform_chevron_analysis` (v1 orchestration), `qsim/deprecated/floquet_calibration_hooks.py`, the F log script `docs/log/2026-12-18_m1-fits/m1_equivalence.py`, and about 17 notebook cells of guan (`20261126_m2_bringup.py`, `20261210_autocal_night.py`, `floquet_calibration.py`, `single_qubit_autocalibrate_v2.py`) and jonginn (`Autocalibrate.py`, `single_qubit_manualcalibrate.py`) that read `results['best_frequency_contrast']` and `best_fit_params_*['omega']`. `fit_chevron` gives the same numbers (`best_contrast_freq`, the row rates in `_rows`).
- `Spectroscopy` stays: `pulse_probe_coupler_spectroscopy.py`, `pulse_probe_f0g1_spectroscopy.py` (positional copy for notebooks), `pulse_probe_f0g1_spectroscopy_stark.py`, and notebook cells of guan and jonginn. `LengthRabiFitting` is deleted (its notebook readers call `fit_length_rabi`).
- `FloquetChevronExperiment` still fits rows with `fitdecaysin`; the Floquet locate node (finding 14, proposal in the storage log) should call `fit_chevron`.
- Positional copies kept for notebooks (each goes when its reader moves): `RamseyFitting.analyze` and `AmplitudeRabiFitting.analyze` write `fit_<ch>` / `fit_err_<ch>` (`oscillation.positional`) (guan `20261125_m1_drift.py`, `20261125_m1_monitor.py`, `20261126_m2_bringup.py`; jonginn `single_qubit_manualcalibrate.py`, `Autocalibrate.py`). `ErrorAmplificationExperiment` and `SidebandStarkAmplificationExperiment` write `fit_avgi` / `fit_prod_avgi_err` ([offset, height, center, sigma]); `SidebandGeneralExperiment` (1D) `fit_<ch>` in the decaying-sine layout (guan `single_qubit_autocalibrate_v2.py` sideband postprocessor); `FluxSpectroscopyF0g1Experiment` `fit_<ch>` in the Lorentzian layout [offset, height, f0, width] (guan `20261125_m1_drift.py`, `20261126_m2_bringup.py`, `single_qubit_autocalibrate_v2.py`; jonginn `Autocalibrate.py`); `SidebandT1GeneralExperiment` `fit_<ch>` as [offset, amp, 0, T1]. `PulseProbeF0g1SpectroscopyExperiment.analyze` still writes `Spectroscopy`'s positional `fit_<ch>`. Their display and trust rules read the named results.
- jonginn's `Autocalibrate.py` / `single_qubit_manualcalibrate.py` M1 cells read `expt._length_rabi_analysis`, which no Experiment sets since the M1 stream (dead code; not storage).
- `AmplitudeRabiEFExperiment` (`fitsin`, no autocal use) and `ramsey_ef.py` (no port) are not moved.
- Dave's `fitting/readout_efficiency.py`: physics and keys unchanged.
- Reasons are still text with a code (`quality.Why`); autocal's recovery rules match phrases (`_core.EDGE`, `NOISE`). Reason enums belong to stream D (`node.py`).
