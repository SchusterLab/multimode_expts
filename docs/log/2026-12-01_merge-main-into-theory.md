# 2026-12-01: merge of `main` into `theory`

guan with Claude. Why: the AGP ensemble classes (`agp_ensemble.py`, `agp_sequential_ensemble.py`,
jonginn, 11-16 to 11-21) were only on `main`, and the best AGP data sets (heralded sequential
ensembles, 500 patterns) need them. Merge base `501d88a` (11-07); `main` had 49 commits that
were not in `theory`, `theory` 27 that were not in `main`.

## Conflicts (6 files)

- `theory/qsim/central_boson.py`: both kept (`disorder_pattern`, `disorder_values`,
  `operator_form_hamiltonian` from `theory`; `fock_number_traces` from `main`).
- `experiments/qsim/agp.py`: a docstring only; `theory`'s `data_paths` sentence and `main`'s
  sentence about the heralded calibration counts. `main`'s code change merged by itself.
- `experiments/qsim/agp_sequential.py`: `theory`'s version. `theory` moved `display` and
  `display_traces` into `agp_display`; `main` had restyled the old copies (jonginn's `a207f6d`,
  "Restore legacy plot styling"). That styling is not in the `theory` sequential classes;
  open for guan and jonginn.
- `measurement_notebooks/jonginn/agp_measurement.py`: `main`'s version, with `theory`'s change
  of `display_correlation(moment=...)` to `display_correlations()` applied again.
- `docs/STATUS.md`, `docs/status/qsim_numerics.md`: the items of both sides.

## Breaks that had no conflict

- `agp_sequential_ensemble.py` imported `experiments.job_paths`, deleted on `theory` on 11-10:
  now `data_paths.locate`.
- The ensemble classes inherit from the AGP classes that `theory` refactored on 11-10. Their
  scans saved `analysis_inputs()` of parts that do not have them (`run analyze_correlations()
  first`), and their `display` reached the stage displays of `agp_display` (a list of figures,
  other data keys: `readout_steps`). Fix: `CentralBosonAGPEnsembleDisorderScan.assembled_arrays`
  saves `data` only, as on `main`; the four displays they used are copied from `main` into
  `experiments/qsim/agp_ensemble_display.py` and called from the ensemble classes. The plots are
  as on `main`.

## Tests

AGP, ensemble, sequential, Fock population, multiparity and vault tests: 243 pass, 8 fail. All 8
failed before the merge: 7 are the known required-name failures (`test_convert_fock_population_catalog`
3, `test_mbr_disorder_ensemble` 4; STATUS "Known test failures"), and
`test_agp_ensemble::test_notebook_plans_multiple_directions_with_the_same_patterns` fails on `main`
too (the notebook has no `agp_plan` cell tag). Real data: the scan HDF5 of
`agp_flow_at_Kerr_28KHz_20261121_longer_series1` loads by its vault key in 1.4 s and draws.
The full suite was not run.
