# 2026-12-13 Kerr replace: every cavity-Ramsey Kerr fit uses fitting/cavity_kerr.py

Branch `labdev-guan/kerr-replace` (stacked on `labdev-guan/kerr-pilot` @ 517a5c8). Author: Claude, for guan.
Step 2 of the Kerr refactor (step 1: `2026-12-13_kerr-pilot.md`).

## What was done

- `fitting/cavity_kerr.py`: a trace can carry the qubit state ('g' or 'e') as a fifth element. The e traces
  get their own D_e, K_e, phi0_e and 1/tau_e; s and the per-drive phases are shared. New result keys
  `chi_khz` = D_e - D (the sign of the old chi), `chi_prime_khz` = K_e - K (the old chi2 is chi'/2),
  `kerr_e_khz`, `detuning_e_khz`, `tau_e_us`, `phi0_e_rad` (each with `_err`), `n_traces_e`. Without e
  traces the fit is the same as before (same starts, same parameter order). Helpers: `gain_sweep_traces`,
  `result_scalars`, `summary_text`, `plot_kerr_ramsey`.
- `experiments/cavity_kerr_analysis.py`: mixin `CavityKerrRamseyAnalysis` with the shared analyze() and
  display(). Each Experiment gives only `kerr_ramsey_inputs(data)` -> (traces, rf, gain_to_alpha).
  analyze() puts the full result on `self.kerr_fit`, the traces on `self.kerr_traces`, and the numbers
  (`result_scalars`) in the data dict.
- Experiments on the mixin: `CavityRamseyGainSweepExperiment` (t2_cavity), `CavityDisplacementGainSweepExperiment`
  (t2_cavity_displacement), `KerrCavityRamseyExperiment` (qsim/kerr; `CavityFluxExcursionRamseyExperiment`
  inherits it), `FloquetDisplacementKerrExperiment`. The mmlab ports inherit them as before.
- Deleted: `CavityRamseyGainSweepFitting` (fit_display_classes), `CavityRamseyKerrFitExperiment` and the
  flux-excursion `fitter_compatibility` / `analyze_peak` / `display_peak`, the rigid per-trace fits of
  qsim/kerr.py and cavity_ramsey_flux_excursion.py with their static helpers, the commented-out copies of
  that code, and the time_peak stash in two save_data methods.
- Notebooks migrated to the new keys (`kerr_khz`, `f_mode_mhz`, `chi_khz`, `kerr_fit_ok`): guan m1_drift,
  m2_bringup, flux_excursion, multiphoton_calibration_v2 guan; jonginn single_qubit_manualcalibrate,
  qsim_experiments.ipynb, multiphoton_calibration_v2_jonginn.ipynb (cells 115, 117); QEC and raph
  multiphoton_calibration_v2.ipynb; 202609_qsim_migration/floquet_displacement_kerr.
- Tests: e-state cases in `tests/test_cavity_kerr.py`; `tests/test_cavity_kerr_experiments.py` runs each
  Experiment's analyze() on fixture or synthetic data.

## Decisions (Claude; for guan to review)

- The result dict is not put into the data dict: slab's save_data writes each value as an array and go()
  saves after analyze(). The data dict gets the result's numbers under their own names, 'ok' as
  `kerr_fit_ok`; the text reason is only in `self.kerr_fit['reason']` and in the display.
- `chi_prime_khz`, not `chi2_khz`: next to `chi2_red` the name chi2 is ambiguous.
- Config updates in notebooks: f_ge is set to `f_mode_mhz` (was f_ge -= detuning_g), kerr and chi_ge from
  `kerr_khz` and `chi_khz` in MHz. The jonginn self-Kerr cell now refuses a fit that is not ok (it refused
  only NaN before).
- gain_to_alpha: cfg.expt.gain_to_alpha if given, else device.manipulate.gain_to_alpha of man_mode_no
  (the old code took index 0 in all cases).
- The old analyze kwargs (track_peaks, fit_indices_g/e, debug, rsq_threshold) are gone; analyze() passes
  its kwargs to fit_kerr_ramsey.

## Physics of the driven cases (open)

The model is one undriven Kerr mode. For `KerrCavityRamseyExperiment` (Kerr-engineering drive on during the
wait), `CavityFluxExcursionRamseyExperiment` (a flux pulse as the wait) and `FloquetDisplacementKerrExperiment`
(the photon swapped through the storages and back), K and D are effective values of the sequence. The
docstrings say so. No model of the drive was added.

## Not migrated (list for the owners)

- `measurement_notebooks/jonginn/multiphoton_calibration_v2_jonginn.ipynb` cells 366-400: analyze_peak,
  display_peak, fit_results['kc'/'delta'], CavityRamseyGainSweepFitting.
- `analysis_notebooks/guan/qsim analysis.ipynb` cells 73-89: fit_results['kc'/'delta'/'fit_good'/'kerr_gain'].
- Not maintained, not touched: `analysis_notebooks/**/dormant/*`, `measurement_notebooks/connie/*`.
