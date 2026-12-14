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
