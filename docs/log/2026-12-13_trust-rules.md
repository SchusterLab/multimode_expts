# 2026-12-13 Trust rules for the common bf5 experiments (labdev `ok`)

Branch `labdev-guan/trust-rules` (from `labdev-guan/kerr-replace` @ 5ac7297). Author: Claude, for guan.

## Why

labdev stores `runs.ok`; the web pages show `ok: false` as "not trusted". `mmlab.jobs.run` sets `ok = cls.trusted(expt)` when the Experiment class has a callable `trusted`, else `ok = False` ("no trust rule for this experiment yet"). No class had one, so every run of a common experiment showed "not trusted".

## What was done

- One pure estimator per family in `fitting/` (arrays in, flat dict out with `ok`, `reason`, values and `_err`; never raises; no labdev import), on the Kerr-pilot template. Shared helpers in `fitting/quality.py`.
  - `fitting/single_shot.py`: `assess_single_shot` (Histogram).
  - `fitting/rabi.py`: `fit_amplitude_rabi` (AmplitudeRabi; `AmplitudeRabiFitting` now fits through it, same fit, start values and pi formula).
  - `fitting/ramsey.py`: `fit_ramsey` (Ramsey, CavityModeRamsey, CavityDisplacementRamsey; `RamseyFitting` now fits through it, same fit).
  - `fitting/decay.py`: `fit_t1`, `exp_decay`, `parity_decay` (T1, CavityModeT1; the two models moved here from `t1_cavity_mode.py`).
  - `fitting/spectroscopy.py`: `fit_lorentzian` (PulseProbe, PulseProbeF0g1), `fit_resonator` (ResonatorSpectroscopy; the old hanger fit from several start values).
- `experiments/trust.py`: mixin `TrustRule` with `trusted()` and `trust_reason()` from `self.trust_result`. The ten v1 classes use it; their `analyze()` sets `trust_result` and writes the estimator's numbers into the data dict (`ss_*`, `rabi_*`, `ramsey_*`, `t1_*`, `spec_*`, so labdev stores them as result scalars). The mmlab ports inherit all of it (no port overrides `analyze`).
- `mmlab/jobs.py` (3 lines, additive): `result["trust"]` is now `expt.trust_reason()` when the class has one (the reason a run is not trusted, or "ok (rule)"), instead of the fixed text "experiment rule".
- `fitting/fitting.py`: `fitdecaysin` / `fitgaussdecaysin` capped the fitted frequency at 50 periods per scan. The storage Ramsey runs (376 points at 8 us, about 60 fringes) could not fit at all (4 of 5 failed, decay stuck at its bound). The cap is now the larger of 50 / scan and the Nyquist frequency of the step; for scans of 101 points or fewer nothing changes.
- `RamseyFitting`: a missing `expt.echoes` raised `AttributeError` (AttrDict), which the old `except KeyError` did not catch.
- Tools: `tools/trust_fetch.py` (labdev read only: copies the runs into `.trust_cache/`, not in git, and checks each data file against the run's `datasets` record), `tools/trust_replay.py` (runs the estimators on the cache; the table and figures below), `tools/trust_fixture.py` (test fixture `tests/data/trust_rules/runs.json`).
- Tests: `tests/test_trust_estimators.py` (synthetic known truth, failure cases, contract), `tests/test_trust_experiments.py` (each class: analyze, then `trusted()` and `trust_reason()`), `tests/test_trust_replay.py` (real-run pins: verdict and key value of 48 runs, all replayed runs but two of the four histograms, which are large), `tests/labdev/test_mmlab_jobs.py` (the ports inherit the rule; the job result carries the reason).

## The rules

Thresholds are those of guan's autocal checks (`labdev-autocal-night`, `experiments/autocal/_checks.py`), which worked on the device, unless a line says otherwise. "snr" is the feature amplitude over the rms of the fit residuals.

| family | ok needs |
|---|---|
| Histogram | blobs >= 3 widths apart (median distance / mean robust width); P(g\|g) and P(e\|e) >= 0.7 at the best threshold; fidelity < 0.9995 (perfect assignment = not physical). Autocal also asked P(e\|g) > 0 and P(g\|e) > 0 separately; dropped, one of them can be 0 with pre-selection. No fidelity floor: a histogram with a poor pi pulse is still a valid readout measurement. |
| AmplitudeRabi | converged fit; pi gain inside the scan (3 % margin); snr >= 4; start within 30 deg of an extremum; pi < 32000. Autocal checked pi/2 / pi in (0.3, 0.7) instead; that ratio is 0.67 for a start mid-swing, so it did not test the start. |
| Ramsey family | fringe frequency in 0.25-1.75 x ramsey_freq; its error < 0.15 x ramsey_freq; snr >= 2.5; decay > 2 steps; >= 1 fringe period in the scan (new). CavityDisplacementRamsey: snr against the white noise of the trace (second differences), floor 3, because at large alpha the fringe is not a sine. |
| T1 family | converged fit with an error on T1; T1 in 0.05-3 x the scan and > 2 steps; snr >= 4; T1_err / T1 <= 0.25 (new; 0.5 let a trace with T1 = 10 x scan pass in synthetic tests). |
| Spectroscopy | converged fit; centre inside the scan (5 % margin); snr >= 5; width between 0.5 step and 0.25 x scan (half width; the resonator kappa is a full width, limit 0.5 x scan); centre error < width. |

CavityModeRamsey with `sweep='phase'` has no rule yet (it says so in `trust`). CavityDisplacementRamsey uses the plain Ramsey rule: one run is one gain, and the Kerr estimator needs a gain sweep.

## Acceptance replay

All stored bf5 runs of these experiments with `entry = mmlab.jobs:run`: 88 runs (Histogram 29, CavityDisplacementRamsey 22, AmplitudeRabi 9, ResonatorSpectroscopy 7, Ramsey 7, CavityModeRamsey 5, CavityModeT1 4, T1 2, PulseProbeSpectroscopy 2, PulseProbeF0g1Spectroscopy 1). 38 of them could not be replayed (next section); 50 were. Figures (every replayed run: data, fit, verdict): `2026-12-13_trust-rules/<Experiment>.png`. Machine-readable table: `2026-12-13_trust-rules/replay.json`.

Verdicts checked by eye on the figures:
- All 4 histograms ok (fidelity 0.86 to 0.96, 5.0 to 5.8 widths). Right.
- All 3 amplitude Rabis ok (pi 6871, 6852, 2855). Right.
- 4 of 4 qubit Ramseys ok. Right.
- CavityModeRamsey 3 ok, 2 not ok: ckj74 and cnh5j have their fringe at about 2 x ramsey_freq (0.0199 MHz at rf 0.01, 0.046 MHz at rf 0.02), so the sign of the detuning is ambiguous; ckj74 is also near the Nyquist frequency (2.5 points per fringe). The fringes themselves are clean; see the open question.
- All 4 CavityModeT1 ok (T1 392 to 1233 us, errors 2 to 7 %). Right.
- The one qubit T1 (c5g5v) not ok: T1 = 215 +- 106 us from a noisy 200 us scan that hardly reaches T1. Right: the number is not believable.
- All 22 CavityDisplacementRamsey ok, including the narrow-peak traces at the highest gains. Right.
- PulseProbeSpectroscopy c4ye3 ok (f0 3563.02 MHz). Right.
- ResonatorSpectroscopy 5 ok, 1 not ok: cnn9p has one glitch point (amps 28 against 5), the best fit takes it for the line (width 0.095 MHz < half a step). A physicist would not trust that run either.

### Summary

| experiment | ok | not ok |
|---|---|---|
| Histogram | 4 | 0 |
| ResonatorSpectroscopy | 5 | 1 |
| PulseProbeSpectroscopy | 1 | 0 |
| AmplitudeRabi | 3 | 0 |
| T1 | 0 | 1 |
| Ramsey | 4 | 0 |
| CavityModeT1 | 4 | 0 |
| CavityModeRamsey | 3 | 2 |
| CavityDisplacementRamsey | 22 | 0 |

### Runs

| experiment | run | started | new ok | reason | key values |
|---|---|---|---|---|---|
| Histogram | c9nqv | 2026-12-11 13:00 | yes |  | fidelity=0.8613, separation_widths=4.969, p_e_given_g=0.02033, p_g_given_e=0.1183 |
| ResonatorSpectroscopy | cx2tv | 2026-12-11 14:17 | yes |  | f0=750.1, width=0.7401, snr=37.96 |
| PulseProbeSpectroscopy | c4ye3 | 2026-12-11 14:18 | yes |  | f0=3563, width=0.1659, snr=13.73 |
| AmplitudeRabi | c8pvf | 2026-12-11 14:18 | yes |  | pi_gain=6871, hpi_gain=3390, snr=13.57 |
| T1 | c5g5v | 2026-12-11 14:19 | no | T1 error 106 us > 25% of T1 | T1=214.9, T1_err=106.2, snr=11.7 |
| Ramsey | c9nxs | 2026-12-11 14:19 | yes |  | freq=0.1038, freq_err=4.718e-05, decay=256.6, snr=14.27 |
| Histogram | cqs26 | 2026-12-11 14:20 | yes |  | fidelity=0.8773, separation_widths=5.045, p_e_given_g=0.01833, p_g_given_e=0.1043 |
| ResonatorSpectroscopy | cexy2 | 2026-12-11 15:38 | yes |  | f0=750.4, width=0.4892, snr=22.49 |
| ResonatorSpectroscopy | c657v | 2026-12-11 15:39 | yes |  | f0=750.3, width=0.4117, snr=26.67 |
| ResonatorSpectroscopy | cqfg6 | 2026-12-11 16:46 | yes |  | f0=750.3, width=0.4403, snr=28.96 |
| ResonatorSpectroscopy | cnn9p | 2026-12-11 16:46 | no | width 0.0952 outside [0.5 step, 0.5 x scan] = [0.1, 5.8] | f0=750.6, width=0.09523, snr=38.62 |
| Ramsey | c8ea8 | 2026-12-11 18:43 | yes |  | freq=0.4157, freq_err=0.0002281, decay=28.49, snr=17.42 |
| AmplitudeRabi | ch7b2 | 2026-12-11 21:32 | yes |  | pi_gain=6852, hpi_gain=3395, snr=18.29 |
| AmplitudeRabi | cbk6d | 2026-12-11 21:32 | yes |  | pi_gain=2855, hpi_gain=1390, snr=16.35 |
| Histogram | cx42s | 2026-12-11 21:37 | yes |  | fidelity=0.9542, separation_widths=5.395, p_e_given_g=0.0182, p_g_given_e=0.0276 |
| Histogram | cw4cb | 2026-12-11 21:37 | yes |  | fidelity=0.957, separation_widths=5.835, p_e_given_g=0.017, p_g_given_e=0.026 |
| Ramsey | crra8 | 2026-12-12 09:25 | yes |  | freq=0.8152, freq_err=0.0004465, decay=652.4, snr=12.6 |
| Ramsey | cyww8 | 2026-12-12 09:26 | yes |  | freq=0.5002, freq_err=0.0005085, decay=5.49e+07, snr=11.17 |
| CavityModeT1 | cx6tw | 2026-12-12 11:43 | yes |  | T1=742.1, T1_err=39.41, snr=17.58 |
| CavityModeRamsey | ckj74 | 2026-12-12 11:46 | no | fringe frequency 0.01989 MHz outside 0.25-1.75 x ramsey_freq 0.01 MHz | freq=0.01989, freq_err=1.148e-05, decay=1906, snr=4.233 |
| CavityModeRamsey | c2bdf | 2026-12-12 11:50 | yes |  | freq=0.02046, freq_err=1.282e-05, decay=1320, snr=4.37 |
| CavityModeT1 | ckq8p | 2026-12-12 13:34 | yes |  | T1=1007, T1_err=25.65, snr=37.03 |
| CavityModeRamsey | cqt7e | 2026-12-12 13:37 | yes |  | freq=0.01501, freq_err=1.747e-05, decay=908.6, snr=5.63 |
| CavityModeT1 | c5myv | 2026-12-12 13:42 | yes |  | T1=1233, T1_err=29.96, snr=40.71 |
| CavityModeRamsey | cnh5j | 2026-12-12 13:45 | no | fringe frequency 0.04612 MHz outside 0.25-1.75 x ramsey_freq 0.02 MHz | freq=0.04612, freq_err=6.311e-06, decay=1031, snr=9.153 |
| CavityModeT1 | c29ec | 2026-12-12 13:50 | yes |  | T1=392, T1_err=27.88, snr=15.04 |
| CavityModeRamsey | c6ab3 | 2026-12-12 13:52 | yes |  | freq=0.03172, freq_err=1.236e-05, decay=877.2, snr=5.752 |
| CavityDisplacementRamsey | cw7w7 | 2026-12-12 16:03 | yes |  | freq=1.102, freq_err=0.001818, decay=3.672e+07, snr=11.92 |
| CavityDisplacementRamsey | crb4d | 2026-12-12 16:07 | yes |  | freq=0.9998, freq_err=0.002373, decay=223.7, snr=5.458 |
| CavityDisplacementRamsey | crac7 | 2026-12-12 16:13 | yes |  | freq=1.003, freq_err=0.001923, decay=37.58, snr=9.334 |
| CavityDisplacementRamsey | cytx8 | 2026-12-12 16:18 | yes |  | freq=1.002, freq_err=0.002716, decay=32.17, snr=17.46 |
| CavityDisplacementRamsey | c54g6 | 2026-12-12 16:20 | yes |  | freq=1.012, freq_err=0.003888, decay=12.58, snr=13.51 |
| CavityDisplacementRamsey | c62yj | 2026-12-12 16:22 | yes |  | freq=1.027, freq_err=0.005094, decay=8.001, snr=14.56 |
| CavityDisplacementRamsey | c87nz | 2026-12-12 16:24 | yes |  | freq=1.05, freq_err=0.005725, decay=6.098, snr=15.98 |
| CavityDisplacementRamsey | c8rt6 | 2026-12-12 16:31 | yes |  | freq=0.7501, freq_err=0.001905, decay=594.3, snr=10.58 |
| CavityDisplacementRamsey | cvq4v | 2026-12-12 16:33 | yes |  | freq=1.103, freq_err=0.001717, decay=5.981e+07, snr=11.29 |
| CavityDisplacementRamsey | cc9dh | 2026-12-12 16:36 | yes |  | freq=1.003, freq_err=0.002528, decay=7.081e+07, snr=7.078 |
| CavityDisplacementRamsey | c93zn | 2026-12-12 16:38 | yes |  | freq=1.001, freq_err=0.001977, decay=4.335e+07, snr=9.568 |
| CavityDisplacementRamsey | c5aat | 2026-12-12 16:40 | yes |  | freq=1.002, freq_err=0.002528, decay=5.918e+07, snr=12.67 |
| CavityDisplacementRamsey | crgg9 | 2026-12-12 16:42 | yes |  | freq=1.004, freq_err=0.003305, decay=2.454e+06, snr=16.42 |
| CavityDisplacementRamsey | c35gp | 2026-12-12 16:44 | yes |  | freq=1.005, freq_err=0.004523, decay=2.192e+06, snr=15.13 |
| CavityDisplacementRamsey | c42e8 | 2026-12-12 16:46 | yes |  | freq=1.006, freq_err=0.006061, decay=7.486e+06, snr=18.58 |
| ResonatorSpectroscopy | ccy4h | 2026-12-12 23:29 | yes |  | f0=750.4, width=0.8666, snr=19.98 |
| CavityDisplacementRamsey | c4ryg | 2026-12-13 12:47 | yes |  | freq=1.125, freq_err=0.001912, decay=795.9, snr=9.797 |
| CavityDisplacementRamsey | c6z2d | 2026-12-13 12:50 | yes |  | freq=1.024, freq_err=0.002317, decay=207.6, snr=6.092 |
| CavityDisplacementRamsey | c8dt2 | 2026-12-13 12:52 | yes |  | freq=1.022, freq_err=0.001893, decay=316.9, snr=10.02 |
| CavityDisplacementRamsey | c2g2g | 2026-12-13 12:54 | yes |  | freq=1.024, freq_err=0.002443, decay=9.04e+06, snr=12.97 |
| CavityDisplacementRamsey | c25kw | 2026-12-13 12:56 | yes |  | freq=1.027, freq_err=0.003392, decay=349.5, snr=17.24 |
| CavityDisplacementRamsey | cnz5d | 2026-12-13 12:58 | yes |  | freq=1.027, freq_err=0.004843, decay=115.4, snr=15.93 |
| CavityDisplacementRamsey | c4eb2 | 2026-12-13 13:00 | yes |  | freq=1.029, freq_err=0.006532, decay=191.6, snr=14.51 |

## Found: labdev data files overwritten (38 runs of 12-11)

For 38 of the 88 runs, `client.load` returns arrays that do not match the run's own `datasets` record (other names or shapes). Example: run cxen2 (Histogram, 12-11 03:57) records Ig/Ie/Qg/Qe of 2000 shots, but its file holds AmplitudeRabi arrays. All of them are runs of 12-11 between 03:56 and about 12:00 with files `/data/runs/bf5/shipped/run_00000NN.h5` (the counter of the `shipped` files restarted near 12-11 13:00, at run_0000002.h5). So the later runs overwrote the files of the earlier ones, and the data of those 38 runs are lost from labdev (unless the worker keeps a copy elsewhere). All 38 paths are also the path of a later bf5 run (checked against every run in labdev). This is a labdev storage bug (path collision when files are shipped), for the labdev agent or Dave. The setups bf1, bfg1 and kiutra also have `shipped/` files, so they may be hit too (not checked). `tools/trust_fetch.py` flags such runs; the replay skips them. Per experiment: Histogram 25, AmplitudeRabi 6, Ramsey 3, ResonatorSpectroscopy 1, T1 1, PulseProbeSpectroscopy 1, PulseProbeF0g1Spectroscopy 1.

## Notes

- `mmlab.jobs.run` applies the `postprocess` config writes even when the run is not trusted. No stored bf5 job used a postprocessor, so nothing was written from an untrusted run yet. It will matter when jobs carry postprocessors (e.g. the single-shot or pi-gain updates): the run is then marked not trusted, but the configuration is still changed. Gating the writes on `ok` is a change in `mmlab/` (Dave's adapter), not made here.
- Trust uses the I channel (the readout phase puts g-e on I after a Histogram calibration), as autocal did.
- Out of scope, not done: sequential sweeps, grids, BoardInfo, ReadoutTrace, ToFCalibration; and LengthRabiGeneralF0g1, MeasDephasing, ReadoutSNR, ACStarkShiftPulseProbe, ReadoutLinearity (they still say "no trust rule for this experiment yet").

## Open questions for guan

1. CavityModeRamsey band: the autocal band (0.25-1.75 x ramsey_freq) is about a frequency correction. For a T2 measurement the clean fringes of ckj74 and cnh5j are believable. Keep "ok = the frequency correction is trustworthy", or relax the band for the cavity-mode Ramsey (T2 is the point there)?
2. Histogram: no fidelity floor now. Should a plain Histogram job need a minimum fidelity (autocal's final shot asks 0.85)?
3. Should a run that is not trusted still write config through `postprocess` (a question for Dave)?


---

## 2026-12-14 Round 2

Branch `labdev-guan/trust-rules-2` (from `labdev-guan/trust-rules` @ e8898f1, which has the overseer's Histogram fidelity floor 0.75, guan's decision). CavityModeRamsey keeps the strict band (guan). Three tasks: the fitted line must sit on the visible feature; a cross-check against autocal's own verdicts; rules for the remaining classes in use.

### 1. Spectroscopy: the fitted line must sit on the visible feature

Problem: ResonatorSpectroscopy cx2tv (12-11 14:17) was ok with f0 = 750.07 MHz, on the slope; its dip is at 749.75 MHz, the other runs give 750.3-750.4 MHz. Cause: the resonator line is an asymmetric (Fano) hanger, a dip and a peak. The hanger f0 sits between them. In cx2tv the scan holds the dip only; the peak (750.57 MHz) is beyond the end of the scan, so the fit extrapolates and puts f0 inside the scan. The centre test cannot see this.

Check now (`fitting/spectroscopy.py: line_features`, `_feature_checks`; both `fit_lorentzian` and `fit_resonator`):
- The fitted curve is evaluated on a grid widened by max(3 full widths, 10 % of the scan); its baseline is the straight line through the two ends of that grid. The significant extrema of the deviation from that baseline (each at least 20 % of the largest) are the line's features: one for a Lorentzian, the dip and the peak for a hanger.
- Every such extremum must be inside the scan with the 5 % margin ("part of the line is outside the scan").
- The largest deviation of the data from the same baseline (3-point running mean) must lie within one full width plus one step of a model extremum ("the fit is not on the visible feature").

This is a property of the line shape, not of one run: a line is measured only when all of its features are in the scan, and the fit describes the data only when its features are where the data's features are.

Replay: one verdict changed, ResonatorSpectroscopy cx2tv ok -> not ok ("model extremum at 750.574 beyond [748.51, 750.49]"). Resonator is now 4 ok / 2 not ok. Tests: a Fano hanger cut so that its peak is in the last 5 % of the scan (f0 inside the trusted window; refused); the two feature checks on a Lorentzian put 5 MHz off the data's peak (refused) and on it (ok). Mutation check: each of the two checks removed, the tests fail.

### 2. Cross-check against autocal

`tools/trust_fetch.py autocal` copies the autocal runs (`entry = mmlab.autocal:autocal`) of every node whose question one of the estimators answers (labdev read only; 203 runs, no data-file mismatch). `tools/trust_autocal.py` runs the estimator on the same arrays and compares with `runs.ok`. Table and figures: `2026-12-14_trust-autocal/` (`autocal.md` per node and per run; `disagreements.png`).

The cross-check found three faults in the estimators. They are fixed; the numbers below are after the fixes. No verdict of the 50 mmlab runs changed with them.
- `fit_lorentzian` used one start, at the largest |y - median|. A single glitch point took it, and the fit missed a real line 10 points wide (storage spectra cty3y.2, cgr6j). Now several starts (the extreme of the raw data and of its 3-point running median; half widths 1, 4, 15 steps), the lowest residual wins (as autocal's `fit_line` and our hanger multistart do).
- The "visible feature" of task 1 first used a 3-point running median. That removes a line one or two points wide (storage spectrum c9ced, a deep 2-point line at 879.0 MHz next to a broad shallow dip). Now a 3-point running mean.
- `fit_ramsey` asked for >= 1 fringe period (my addition in round 1). The 14 ladder Ramsey runs hold 0.66-0.78 periods; each passes its turning point clearly, and the frequency repeats from day to day within its fit error (g0-e0: 0.1945, 0.1952, 0.1934 MHz, error 0.003 MHz). Now >= 0.5 periods (the turning point must be in the scan); the frequency-error test stays the precision check.

Agreement per node:

| autocal node | estimator | runs | both ok | both not ok | ok only by autocal | ok only by new rule |
|---|---|---|---|---|---|---|
| readout.res_spec | ResonatorSpectroscopy | 1 | 1 | 0 | 0 | 0 |
| readout.single_shot | Histogram | 5 | 5 | 0 | 0 | 0 |
| qubit.ge_spec | PulseProbeSpectroscopy | 5 | 5 | 0 | 0 | 0 |
| qubit.ge_ramsey | Ramsey | 5 | 5 | 0 | 0 | 0 |
| qubit.ge_amprabi | AmplitudeRabi | 5 | 5 | 0 | 0 | 0 |
| qubit.ge_ramsey_fine | Ramsey | 5 | 5 | 0 | 0 | 0 |
| qubit.t1_ge | T1 | 5 | 5 | 0 | 0 | 0 |
| qubit.ef_spec | PulseProbeSpectroscopy | 5 | 5 | 0 | 0 | 0 |
| qubit.ef_ramsey | Ramsey | 6 | 5 | 1 | 0 | 0 |
| qubit.ef_amprabi | AmplitudeRabi | 5 | 5 | 0 | 0 | 0 |
| qubit.ef_ramsey_fine | Ramsey | 5 | 5 | 0 | 0 | 0 |
| qubit.t1_ef | T1 | 5 | 4 | 0 | 1 | 0 |
| qubit.single_shot_final | Histogram | 5 | 5 | 0 | 0 | 0 |
| ladder.*.qspec | PulseProbeSpectroscopy | 10 | 6 | 4 | 0 | 0 |
| ladder.*.ramsey | Ramsey | 14 | 14 | 0 | 0 | 0 |
| ladder.*.amprabi | AmplitudeRabi | 14 | 14 | 0 | 0 | 0 |
| ladder.*.lenrabi | LengthRabiGeneralF0g1 | 10 | 10 | 0 | 0 | 0 |
| ladder.*.lenrabi_final | LengthRabiGeneralF0g1 | 9 | 9 | 0 | 0 | 0 |
| manipulate.parity_freq | PulseProbeSpectroscopy | 4 | 4 | 0 | 0 | 0 |
| manipulate.cavity_ramsey | Ramsey | 7 | 5 | 2 | 0 | 0 |
| manipulate.single_shot_ar | Histogram | 5 | 5 | 0 | 0 | 0 |
| storage.*.spec | PulseProbeSpectroscopy | 68 | 27 | 34 | 4 | 3 |
| **all** | | 203 | 154 | 41 | 5 | 3 |

The 8 runs where the verdicts differ, and why:

| run | node | autocal | new | which is right |
|---|---|---|---|---|
| cy5qj.4 | qubit.t1_ef | ok (T 120 us) | no (T1 22 us, too short for the 490 us scan) | New rule. The trace is not an exponential: a fast drop in 20 us, then a slow drift up. autocal's 4-parameter fit gave 120 us; the other days give 174-196 us. A wrong T1_ef was applied. |
| cv4th | storage.M1-S6.spec | ok (x0 1236.42, width 0.0001 MHz) | no | New rule. The fine scan (0.012 MHz step) shows no line; autocal fitted one noise point (width 1/100 of a step; autocal has no lower width limit) and applied it. |
| c4cxy, cmfj3 | storage.M1-S6.spec | ok (x0 1236.13) | no (width 0.037 MHz < half a step) | A different question. The line is real (seen twice, snr 18) but narrower than the 0.08 MHz step, so its shape is not measured; its centre is known to about one step. autocal only needs a seed for the next scan. Note: the fine scan cv4th that followed, over 1236.01-1236.73 MHz, did not see this line. |
| c7xwr, c7xwr.2 | storage.M1-S4.spec | no / ok | ok / no | Neither. M1-S4 shows two or three lines narrower than the step (879.9, 880.3, 881.15 MHz). A one-line fit picks one of them, and each rule's verdict depends on which. The scan needs a finer step. |
| c4894 | storage.M1-S4.spec | no (snr 4.7) | ok (878.67 MHz) | New rule, probably. The line is 3 points deep to -3 on noise 0.2; autocal's fit missed it. A second dip at 878.95 MHz is there too (as above). |
| ch9vv.2 | storage.M1-S7.spec | no (jump 21.9 MHz > limit 6) | ok | A different question. The line is clean (snr 8.8); autocal refused only the size of the change from the old value. The estimators have no memory of old values. |

Summary of the cross-check: on the 203 runs where both rule sets ask the same question, they agree on 195. The new rules caught two wrong values that autocal applied (cy5qj.4 T1_ef, cv4th storage frequency). autocal's checks found three real weaknesses of the estimators (fixed above). The remaining differences are a different question (memory of the old value; resolved line shape vs seed) or an under-resolved measurement (M1-S4). Pins: `tests/test_trust_autocal.py` (the 8 runs, the 2 glitch spectra, c9ced, one ladder Ramsey, two length Rabis; fixture `tests/data/trust_rules/autocal_runs.json`).

### 3. Rules for the remaining classes in use

| class | estimator | ok needs | real runs |
|---|---|---|---|
| LengthRabiGeneralF0g1 | `fitting/rabi.py: fit_length_rabi` (the fitdecaysin call of `LengthRabiFitting`; the pi length formula of the Experiment, now taken from the estimator) | converged fit; pi length inside the scan (3 %); snr >= 4; >= 6 points per Rabi period (autocal `swap_rabi`: an undersampled swap was fitted at the wrong period, 12-13 cc75h); start within 30 deg of an extremum. 2D chevron: not ok, "a diagnostic map". | The 2 mmlab runs (12-11 04:37, 04:42) lost their data file (section above). On the 19 autocal length Rabis (f0-g1, f1-g2, f2-g3): all ok, pi lengths equal to autocal's; autocal also all ok. |
| CavityModeRamsey sweep='phase' | `fitting/ramsey.py: fit_phase_fringe` (`fit_fringe` and `fringe` moved here from `t2_cavity_mode.py`) | >= 6 phases; no gap > 90 deg on the circle; fringe amplitude >= 5 x its error (then phase0 is known to about 11 deg). A fringe below that is a real loss of coherence, but its phase0 is noise; the rule judges both numbers. | No stored run uses sweep='phase'. |
| MeasDephasing, ReadoutSNR, ACStarkShiftPulseProbe, ReadoutLinearity | none | Dave's themes: rules were written in round 2 and reverted in round 3 (guan). They show "no trust rule for this experiment yet". See round 3. | |

Where the rule lives: the v1 classes (LengthRabiGeneralF0g1, CavityModeRamsey) set `trust_result` in `analyze()`, and the mmlab ports inherit it. No change in `mmlab/` beyond the 3-line `mmlab/jobs.py` trust reason.

Replay after round 2 (`2026-12-13_trust-rules/replay.md`, regenerated): Histogram 4/0, Resonator 4/2, PulseProbe 1/0, AmplitudeRabi 3/0, T1 0/1, Ramsey 4/0, CavityModeT1 4/0, CavityModeRamsey 3/2, CavityDisplacementRamsey 22/0 (ok / not ok); 40 runs skipped (data file mismatch: the 38 of round 1 and the 2 length Rabis).

Tests added in round 2 (after the round-3 revert): estimators (feature checks; Lorentzian glitch start and 2-point line; Ramsey turning point; length Rabi truth, pull and 4 failure cases; phase fringe truth, pull and 3 failure cases), experiments (LengthRabi and CavityModeRamsey phase: analyze then trusted; pi length in the data), real-run pins (cx2tv now not ok; autocal runs), labdev (the LengthRabi port inherits the rule). Mutation checks: each check of the length Rabi (points per period, start) and of the phase fringe (gap, significance) and the Ramsey period floor removed in turn: the tests fail; also the 2 feature checks of task 1, the Lorentzian multistart and the running mean.

Full suite (uv venv, without tests/labdev): before 37 failed / 1988 passed / 44 errors; after 37 / 2041 / 44, the same failure set (none in trust code). tests/labdev (labdev venv): 542 -> 545 passed. Note: a plain `uv run pytest` now stops at collection in the uv venv: five tests/labdev modules import `WriteLabel` from `qick.asm_v2`, which the shared `../qick` checkout (tProc v2 revision 21) does not have. Not caused by this branch; run tests/labdev in the labdev venv.

### Open questions for guan (round 2)

4. The storage spectra of M1-S4 hold two or three lines narrower than the 0.08 MHz step (879.9, 880.3, 881.15 MHz). This is about the measurement, not the rules: a finer step would show what they are.
5. autocal applied two values that the new rules refuse (cy5qj.4 T1_ef 120 us; cv4th storage M1-S6 frequency from a noise point). Use the new estimators in autocal too?

## 2026-12-14 Round 3

guan decided two things: an unresolved spectroscopy line is judged by its centre, and Dave's themes are left alone for now. The device session then judged some 0.40 mA runs by eye; they are pins now.

### 1. Unresolved spectroscopy line: the centre decides

Before: a Lorentzian narrower than the scan step was not ok ("width < half a step"). Now (`fitting/spectroscopy.py: fit_lorentzian`, `line_points`, `_line_checks`, `_mark_unresolved`): when the fitted width is below the width limit, the line is "unresolved" and ok needs
- at least 2 points of the line that stand out from the noise: points within one step plus one full width of f0 whose deviation from the median is >= 3 x the white-noise sigma (`noise_sigma`, from point-to-point differences), on the side of the line;
- a centre error below half a step;
- all the other checks (on the visible feature, inside the scan, snr, maximum width).

The result then has `width_resolved=False`, `width_fit` (the fitted number), `width` = half a step (an upper bound), `width_err` NaN, and the note "width not resolved: narrower than the scan step ..., width <= ...". labdev shows the note in `trust`: "ok (Lorentzian line; width not resolved ...)".

Why 2 points and no exception for a very deep single point: a single point cannot be told from a glitch, however deep. The glitch run cnn9p has one point at 28 sigma; the real unresolved lines c4cxy and cmfj3 have 3 adjacent points at 9 to 19 sigma; cv4th (a one-point glitch, no line) has no point beyond 2.1 sigma. A real line that shows in one point only needs a finer scan anyway, so the rule loses nothing useful.

The hanger (`fit_resonator`) does not use this path. The readout resonator is never narrower than a step, and next to a broad hanger the neighbours of a glitch stand out from the median (cnn9p would count 3 points). It keeps `width_resolved=True` and the old width check.

Verdict changes: autocal storage M1-S6 spectra c4cxy and cmfj3 are now ok (1236.13 MHz, width not resolved). cv4th stays not ok (0 points stand out). c5and stays not ok (1 point; reason now "only 1 point ... cannot be told from a glitch"). The mmlab replay does not change.

### 2. Dave's themes reverted

MeasDephasing, ReadoutSNR, ACStarkShiftPulseProbe and ReadoutLinearity are back at their state on e8898f1 (`fitting/readout_efficiency.py`, `mmlab/experiments/single_qubit/readout_efficiency.py`, `experiments/single_qubit/acstarkshift_spectroscopy.py`, `tests/labdev/test_readout_efficiency.py`); their estimators, tests, pins, figures and tool code are removed. On this branch `mmlab/` differs from origin/labdev only by the 3-line `mmlab/jobs.py` trust reason, plus two qsim files (`cavity_ramsey_flux_excursion.py`, `floquet_displacement_kerr.py`) that come from the base commit 5ac7297 of `labdev-guan/kerr-replace`, not from this branch.

### 3. Runs judged by eye (0.40 mA, device session)

Pins in `tests/test_trust_autocal.py` (fixture rebuilt; the autocal storage `len_rabi` nodes now map to `fit_length_rabi`). The chevron 12500 (2D) and the error-amplification runs 12502-12506 have no estimator here.

| run | eye | autocal | ours | note |
|---|---|---|---|---|
| 12498 c4894 spec | fail, then retry | not ok (snr 4.7) | ok, 878.669 MHz, snr 13.7 | Disagrees with the eye and autocal. The line is 3 points deep; the retry 12499 gives the same centre within 0.01 MHz. |
| 12499 c4894.2 spec | good | ok | ok, 878.660 MHz | |
| 12501 c4894.4 len_rabi | good | ok | ok, pi 1.687 us | |
| ckt6s S2 len_rabi | good | ok | ok, pi 1.636 us | |
| ccc63 S3 len_rabi | good | ok | ok, pi 1.111 us | |
| c554t S5 len_rabi | good | ok | ok, pi 2.270 us | |
| cc75h S6 len_rabi | bad (aliased) | ok | not ok, 3.9 points per period < 6 | Agrees with the eye (round-2 sampling check). |
| cf5hb S5 spec | bad | ok | ok, 1055.097 MHz, snr 8 | The "R^2 0.14" run is the error-amplification scan cf5hb.4 (no estimator here; autocal's `ea_baseline` covers that family). The spec line is right: the good swap c554t ran at 1055.097 MHz. |
| cr9wd S1 len_rabi | bad (half depth) | ok | not ok, depth 0.48 | New depth check (below). |
| c8bht S4 len_rabi | bad (half depth) | ok | not ok, depth 0.45 | New depth check. |

Depth check (`fit_length_rabi(..., levels=(Ig, Ie), min_depth=0.6)`). The run stores the single-shot g and e readout levels in its device record (`cfg.device.readout.Ig/Ie`; c8bht: -6.42 and 2.43). The repo already maps avgi to a population with (y - Ig) / (Ie - Ig). A full swap moves the qubit between g and e, so its depth 2|A| is the readout contrast, about 0.7 to 1.0 of |Ie - Ig|; a detuned swap is a clean oscillation of only part of that. Measured: the 19 ladder swaps and the storage swaps the eye accepted have 0.75 to 1.00; cr9wd 0.48, c8bht 0.45, and an earlier M1-S1 swap cbj9d (12-12, not judged by eye, autocal ok) 0.35. The limit 0.6 sits in that gap; it is set from the data, but it is a physical bound (half of a full swap), not a value tuned to one pin. Without levels in the config the check is skipped. The Experiment reads the levels of its qubit from the config; the tools read them from the stored run. cbj9d is a new disagreement with autocal (pinned).

Cross-check now: 220 runs, 210 agree. New disagreements against round 2: cbj9d, cr9wd, c8bht, cc75h (ours not ok, autocal ok); c4cxy and cmfj3 no longer differ.

Their shape rule ("look at start level, sampling, baseline, not only R^2 / snr") against ours:
- Sampling: yes, length Rabi >= 6 points per period; Ramsey >= 0.5 period; T1 span; spectroscopy step vs width (unresolved path).
- Baseline: yes for spectroscopy (the visible-feature check against the model baseline, extrema inside the scan); no for error amplification (no estimator; autocal `ea_baseline`).
- Start level: partly. The length Rabi must start within 30 deg of an extremum, but either one; autocal `swap_rabi` also knows which one (photon in M1 starts high). With the readout levels this could be added; not done (not asked, and the start side depends on the sequence).
- Depth against reference levels: yes for the length Rabi now (above), not for the other families.

### Tests and suite (round 3)

Added: unresolved line ok with a width bound; a one-point glitch is not an unresolved line; a resolved line keeps its width; the half-step centre check; length Rabi depth (estimator truth with and without levels; the Experiment reads Ig/Ie from its config); pins for the eye runs and cbj9d. Mutation checks: `min_points=1`, the half-step check, the depth check and the Experiment's levels wiring removed in turn: the tests fail.

Trust tests: 178 passed (`tests/test_trust_*.py`). Full suite (uv venv, without tests/labdev): 37 failed / 2039 passed / 44 errors, the same failure set as the baseline (none in trust code). tests/labdev (labdev venv): 543 passed (542 on the base, plus the LengthRabi port; the round-2 readout-efficiency tests are reverted).
