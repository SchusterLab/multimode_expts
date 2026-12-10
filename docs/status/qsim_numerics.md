# Where things stand: qsim analysis and numerics

**Last updated: 2026-12-09** (12-09: MBR spectra and ensembles with every stage; 12-08: every AGP ensemble stage in the scan file, stage figures on the notes; 12-02: any data set loads by its note key; 12-01: AGP data sets are vault notes, merge of `main` into `theory`; 11-17: sequential ensemble spectrum display; AGP ensemble display appearance; sequential disorder-ensemble metric; named AGP data sets as of 11-03; spectral display as of 10-26; level-statistics verdict and lab book as of 10-25; `theory/` package and
the AGP analysis of 10-24; the rest as of 2026-10-06: all 25 data sets converted, the "D72" sets
regrouped; issue 5: the library reads only the files).
Theme: analysis, numerics, fitting (`fitting/`, `analysis_notebooks/`, offline tools). This file is overwritten at
the end of each work session on this theme; git keeps the old versions. Cross-theme items and
the branch rules are in `docs/STATUS.md`.

## What is next

- **MBR data sets: every stage in the top-level file, figures on the notes (2026-12-09, guan
  with Claude; branch `theory`).** Record `docs/log/2026-12-08_mbr-dataset-notes.md`, stages
  `docs/qsim/mbr_dataset_stages.md`. Rebuilt in place, saved values unchanged: 9 spectra, 8 of
  10 disorder ensembles, the calibration set `september_N3`, the 4 orthogonality matrices and
  `august_N1_propagator` (`tools/rebuild_assembled.py`, one write rule
  `assembled_data.replace_in_roots`); stage figures through `expt.stage_figures()`
  (`tools/dataset_notes.py figures`).
  Known limit: Matrix Pencil poles of underdetermined fits depend on the machine (pippin and
  the Mac differ in 1 of 35 poles in 3 realizations of `sep02_pairs_K20_g15` and
  `sep02to04_pairs_K3p6_g15`; those 2 files are not rebuilt). Fixing pole extraction is out of
  scope for now. The 18 HamTomo files of 2026-11-18 to 12-04 (all measured; none pending)
  rebuilt the same way, with the tomography stage: the file keeps the calibration's q = 0
  self-returns, and `from_h5file` runs the tomography again and checks it.

- **AGP ensemble scans: every stage in the scan file, figures on the notes (2026-12-08/09, guan
  with Claude; branch `theory`).** Spec `docs/qsim/dataset_stages.md`, record
  `docs/log/2026-12-08_dataset-stages.md`. The 9 `CentralBosonAGPSequentialEnsembleDisorderScan`
  files are rebuilt on pippin and slab (`tools/rebuild_ensemble_scans.py`). Each file holds the
  populations, the bootstrap draws and every stage (correlation, background, spectrum, AGP
  against mu and W) with errors and theory; the old files are in
  `assembled_data_old_20261208/` and `..._20261209/`. Stage figures on each note:
  `tools/dataset_notes.py figures <key>`. Next: guan's answers to the open items in the record
  (theory Kerr, deleting old files and the superseded `subtract_dc` path); the same stages for
  family 1 and MBR (`docs/qsim/mbr_dataset_stages.md`, proposal only).

- **AGP data sets are notes in the vault (2026-12-01, guan with Claude; branch `theory`).**
  Spec `docs/dataset_notes.md`, record `docs/log/2026-12-01_dataset-notes-spec.md`. 34 notes in
  `<vault>/Lab/datasets/AGP/`; `registered_scans()` lists the current notes of
  `CentralBosonAGPDisorderScan` (23); `load_scan(key)` finds a key through the notes (any status).
  `agp_scans.yaml` is deleted. Needs `MULTIMODE_VAULT_ROOT` in `.env` on every machine that loads
  by key, pippin too (`G:/Shared drives/SLab/Multimode`). Tables: `Lab/datasets/datasets.base`, index
  `Lab/datasets/AGP.md`. Next: the writer in `save()` on `main` after jonginn agrees. Any class by key: `vault_datasets.load(key)` (12-02, `docs/log/2026-12-02_agp-ensembles-load.md`).
- **Data roots; a scan analyzes from its one HDF5 (2026-11-10, guan with Claude; branch `theory`,
  not committed).** Record: `docs/log/2026-11-10_data-roots-and-scan-h5.md`. All file lookup is
  `experiments/data_paths.py` (`locate`, `resolve_job_paths`; `MULTIMODE_DATA_ROOTS` in `.env`,
  several roots). The scan HDF5 now holds each W's analysis inputs; `load_scan(key)` reads only
  that file (0.01 s against 6-15 s per small scan) and `analyze()` gives the same numbers as the
  job files. `agp_table` (in `agp.py`) is the summary table; `agp_summary_20261110.py` only loads,
  analyzes and draws. `tools/rewrite_scan_h5.py` writes a scan's HDF5 again from its jobs; the
  old HDF5 moves to `<experiment>/assembled_data_old_<YYYYMMDD>`.

- **AGP re-analysis of all nine scans; the load reads every job file (2026-11-10, guan with
  Claude; branch `theory`, not committed).** Record: `docs/log/2026-11-10_agp-summary-and-load-time.md`.
  Notebook `analysis_notebooks/guan/agp/agp_summary_20261110.py`; five new registry keys for the
  11-05..07 scans; deck https://claude.ai/artifact/U3miLCq9jrxnrUJ4TSgjt8. `load_scan` opens
  about 960 job files over SMB (about 0.5 s each, 8 min in all); the aggregate h5 loads in 0.5 s
  but cannot be analyzed again. **Next (guan to decide):** self-contained aggregates (store the
  `analyze` inputs, save again on pippin) or run on pippin; move the notebook's table and
  summary plots into `experiments/qsim/agp.py`; confirm the Kerr set point of the 11-05..07 runs
  (all record K = -27.13 kHz).

- **AGP displays are one set of stages (2026-11-10, guan with Claude; branch `theory`).** Record:
  `docs/log/2026-11-10_agp-display-stages.md`. All four AGP classes (single and sequential,
  one W and the scan) share `experiments/qsim/agp_display.py`: `display_populations`,
  `display_correlations` (as measured, no theory), `display_traces` (C_1 against the closed
  system and the fitted decay), `display_spectrum`, `display_agp_mu`, and on the scan
  `display_agp`. `display()` draws all stages that have data, raw to abstract; not analyzed, it
  runs the settings-free `analyze_correlations()` first. `analyze` is split into step methods;
  the sequential copy of it is gone.

- **Sequential ensemble spectra (2026-11-17).** The joint scan now overrides
  `display_spectrum()` for saved `C1(W, direction, time)` arrays. The inherited
  scalar-probe display failed on the additional direction axis. The override
  reuses the existing one-sided cosine-transform weights, with one panel per W
  and selected direction, matching saved theory and optional normalized AGP
  filters. The spectrum layout follows the legacy 9-inch columns and 2-inch
  rows, compact W labels, hidden right-axis ticks and a single small legend.
  Arrays-only HDF5 views need no raw JOB reload or reanalysis. Saved
  pointwise errors are not treated as a time covariance, so no spectral error
  band is inferred. Validation: all 10 joint assembly tests pass, including
  known-frequency/amplitude regressions for corrected/raw saved correlators.
  Record: `docs/log/2026-11-17_sequential-ensemble-spectrum.md`.

- **AGP ensemble display appearance (2026-11-17).** At jonginn's request, ensemble
  AGP scans use the original `CentralBosonAGPDisorderScan.display()` appearance:
  white background, no grid, four black spines, 14-point base font, blue measured
  points, gray `x:` same-window theory and black dashed infinite-time theory.
  This is an explicit exception to the newer `fitting.plot_style` appearance.
  KK/KW/WW metric panels are side by side for each cutoff; returned axes keep
  their existing `(component, cutoff)` indexing. Estimation and acquisition are
  unchanged. Validation: 28 existing tests pass and seven synthetic display
  renders were checked. Record: `docs/log/2026-11-17_agp-display-appearance.md`.

- **Sequential ensemble metric (2026-11-16, local implementation).**
  `fitting/qsim/agp_metric.py` constructs symmetric cross correlators from saved
  per-realization labels, applies the original disorder patterns before averaging,
  and integrates every component with the same existing time kernel. The local
  axes are K and pulse detunings (derivatives q_M1 and -n_s); the projected axes
  are K and W. Physical metrics use kHz^-2; scaled metrics and diagonal AGP keep
  the existing coupling-squared convention. Original labels, preparation-herald
  masks and patterns survive W=0 and raw-HDF5 replay. Joint realization and
  shared-calibration bootstrap errors record requested/valid draw counts.
  Missing metric entries remain NaN, and no positivity projection is applied.
  `theory.qsim.agp_ensemble.ensemble_metric_prediction` supplies independent
  infinite-time and analytic finite-window comparisons, never corrections.
  Assembly and notebook: `experiments/qsim/agp_sequential_ensemble.py` and
  `measurement_notebooks/jonginn/agp_sequential_ensemble_measurement.py`.
  Both joint assembly classes now have a single ensemble parent, without
  diamond inheritance. The small sequential occupation-union setup is adapted
  with source/reason docstrings; plotting is explicitly delegated.
  Validation after removing assembly diamonds: 94 tests pass, with two old
  missing-firmware mock tests deselected. All implementation functions are at most 71 lines; the bootstrap
  shares exact label-linear sufficient statistics rather than full score tensors.
  Record: `docs/log/2026-11-16_sequential-ensemble-agp-metric.md`.

- **Disorder-ensemble AGP (2026-11-16).** New
  `experiments/qsim/agp_ensemble.py` assembles one population JOB per Fock
  state and one part per W; all JOBs share the same explicit realization table.
  `fitting/qsim/agp_ensemble.py` uses the existing kernel with joint-realization
  bootstrap covariance and shared readout-calibration uncertainty. Single-shot
  noise and finite-ensemble variation are not separated. The new path defaults
  to mu = g L/D in kHz; saved AGP is dimensionless g^2 ||A_mu||^2.
  `theory/qsim/agp_ensemble.py` averages predictions over the original saved detunings,
  separately saving analytic finite-window and infinite-time values; the
  Experiment also saves the sampled-window comparison. No theory correction,
  decay fit, background subtraction, clipping, or tail completion enters the
  measurement estimator. All implementation is in new modules; old paths remain.
  Validation: 80 targeted tests pass, including named HDF5/manifest round trips.
  **Next:** device validation of acquisition. Record:
  `docs/log/2026-11-16_agp-disorder-ensemble.md`.

- **AGP data sets have names; jonginn's 10-29 remeasure to-dos A1-A5 done (2026-11-03, guan with
  Claude).** Record: `docs/log/2026-11-03_agp-remeasure-names.md`; notebook
  `analysis_notebooks/guan/agp/agp_remeasure_20261029.py`. Load data sets by key: `load_scan("s7_fine")`
  (`analysis_notebooks/datasets/agp_scans.yaml`, replaced by vault notes on 12-01). Each W keeps AGP(mu) on `DEFAULT_MU_KHZ` and S(f);
  `scan.acquire(runner, name)` saves W by W. Open: W = 160 kHz (3 of 15 jobs, no measurement for now);
  jonginn's answer on the 7 S6 jobs of 10-23; 43 tests fail until `tools/migrate_mbr_jobs.py` and
  `tools/convert_fock_population_catalog.py` give
  names (guan, separate fix); the old files in `assembled_data_old_20261103` can go when guan agrees.

- **Level statistics: can MBR spectra show level repulsion turn on? Verdict (2026-10-25 evening, Claude,
  full rein).** Read the vault page first:
  `G:\Shared drives\SLab\Multimode\Lab\guan\LevelStatistics\LevelStatistics - overview.md`; short record
  `docs/log/2026-10-25_level-statistics-verdict.md`; scripts `analysis_notebooks/guan/level_stats/labbook/`.
  Yes from the linear limit, not from the dark-mode limit, not tonight: complete N = 3 basis at W/g 2-2.4,
  count merged poles by their integer weights, compare P(r<0.25) shape by shape with the linear spectrum
  from N = 1 data of the same pattern. 11-13 shapes at K/g -1.8 (18-25 at the present -0.9); 120-275 h of
  device time. Resolution is not the limit with a complete basis (the frozen sparse fit + counting is
  within +0.00..+0.06 of exact on synthetic traces, even at 92 us); the shape count is. The Sep 10 data
  pass the frozen test (0.31 +/- 0.06 vs model 0.32). An idle per Trotter pulse (scramble_sync_cycles 34,
  a cheaper way to a high K/g) does not work as it is: M1 and the storages barely exchange, and no
  one-body Hamiltonian fits (device check, 10-25). **Next (user to decide):** a campaign, at a new coupler
  set point with |K| ~ 35-40 kHz (measure M1 T2 there, rerun `q10_fitter_check.py` at its hardware first).

- **AGP from the time traces: overnight lab book (2026-10-25, Claude).** Read the
  vault page first: `G:\Shared drives\SLab\Multimode\Lab\guan\AGP\2026-10-25 lab book - AGP from time traces.md`
  (12 questions, figures, comments as `> [!question]`); short record
  `docs/log/2026-10-25_agp-labbook-night.md`. New: `theory.qsim.open_system` (Lindblad central
  boson, rates per mode), `theory.qsim.agp.window_agp`; scripts `analysis_notebooks/guan/agp/labbook/`.
  State: the decay of C_1 is M1 loss + M1 dephasing (no free parameter); W = 0 needs 2-4 kHz
  residual detunings; the measured AGP agrees with the closed system where resolvable (Kerr at all
  W, S7 at W <= 60 kHz, mu >= mu_min). **Next (user to decide):** a background option in
  `analyze()` (exp fit + fit-start scan + 0.13 x DC-term systematic); the large-W extra damping.
  2026-10-26: `CentralBosonAGPDisorderScan.display_spectrum()` shows the spectral function S(f)
  of the measured C_1 with the closed system and the AGP filters; lab book `q13_spectrum.py`;
  record `docs/log/2026-10-26_agp-spectrum.md`. Open: the low-frequency weight (< 5 kHz) after
  background subtraction differs from the closed system (S7 at large W: less; Kerr: more).
- **`theory/` package (2026-10-24, seb; `docs/qsim/theory_package.md`,
  `docs/log/2026-10-24_theory-package-agp.md`).** Models in `theory/` (parameters ->
  predictions), estimators in `fitting/`. `fixed_n_hamiltonian` is now
  `theory.qsim.central_boson`; `theory.qsim.agp` has the closed-system C_1(t) and AGP;
  `fitting.qsim.agp` the exact kernel weights, T1 compensation and calibration errors. Example:
  `analysis_notebooks/guan/agp/agp_disorder_scan.py`. The DC-background study of 10-24
  (`analysis_notebooks/guan/agp/agp_dc_background.py`) is superseded in its conclusions by the lab book
  (realistic open model instead of a toy).
- **Read in the lab vault, with figures** (2026-10-05; `docs/log/2026-10-05_pole-views-and-vault.md`):
  `G:\Shared drives\SLab\Multimode\Lab\guan\qsim_analysis\pole_finding\`, built by
  `analysis_notebooks/guan/pole_finding/views_sep10.py`; guan comments with `> [!guan]` callouts (read
  them first). A fitter is judged by three views (`fitting/qsim/poles/views.py`): poles on the
  per-row FFT, the stick diagram, the r histogram. On Sep 10 the model is near Poisson (<r> 0.415);
  A, B, C show false repulsion (0.50-0.57); T1T3 matches (0.414). First feasibility map
  (`feasibility_map.py`; vault page `2026-10-05_feasibility_map.md`): at the Sep 10 hardware the
  resolution keeps the model's r shape only at large disorder (delta/g 6-10); the model's most
  chaotic cells reach <r> 0.50-0.52. Removing the row offsets (per-photon pattern) lifts the
  late form factor from 0.30 to 0.85 of the model. **Next:** check the bound stand-in against T1T3
  on synthetic ensembles at 3 points; a whole-shape test between two points; reachable K and
  delta (guan); the integer-weight penalty with per-photon offsets.
- **Jonginn's newer notebook work is migrated/retired** using his issue 7 decisions
  (`docs/log/2026-10-05_jonginn-notebook-migration.md`). The Sep10 full-basis ensemble
  now has a catalog-backed section in `analysis_notebooks/202609_qsim_migration/mbr_disorder.py`,
  beside the historical 7-1 reproduction. It shows spectra, level matches and the form factor.
  Optional `readout_refit=True` preserves the legacy IQ diagnostic in reusable modules and
  saves its fit provenance; it cannot repair active reset. Sep10's experimental Matrix Pencil
  settings were not promoted to global defaults. Five old Jonginn notebooks and the notebook
  test exceptions are removed. Shared code is on local `guan` and merged into `qsim-analysis`.
  **Next:** run the updated notebook with pippin data mounted, and publish/merge the branches
  for prod. Final focused checks: 209 passed. Saved-data checks here require the unavailable
  data tree; hardware was not accessed.
- **The survey of every pole-finding method on the Sep 10 ensemble is running unattended**
  (tmux `nb`, window `survey`; `analysis_notebooks/guan/pole_finding/survey_sep10.py`; record
  `docs/log/2026-10-02_sep10-pole-survey.md`). Output:
  `C:\experiments\260818_qsim_spectroscopy\derived_data\pole_finding\sep10_survey\` (`survey.log`
  and CSVs). **Next:** read the results, write the tables into a log entry, and decide: the
  offset prior for this set (T1 finds row offsets of 4.7 kHz rms, up to 11.7 kHz, on r=0, against
  a 0.5 kHz prior), the T3 merge threshold at 35 rows, and the Matrix Pencil settings. Then T2's
  row-sum bound. `experiments/qsim/pole_data.py` now accepts realizations without a recorded Kerr.
- **All 25 data sets are converted** (`analysis_notebooks/datasets/mbr_datasets.yaml`; records
  `docs/log/2026-10-02_dataset-catalog-and-conversion-round.md` and
  `docs/log/2026-10-06_issue5-d72-and-loaders.md`). The five old "D72" (notebook section 7-2)
  sets were not off-diagonal: each realization mixes diagonal pairs (407 files) and
  off-diagonal pairs (188). Renamed `sepNN_pairs_*`, kind `disorder_pairs`: the diagonal pairs
  are a partial-basis `MBRDisorderEnsembleExperiment` (`manifest`), the off-diagonal ones one
  `MBRTimeTraceSetExperiment` per realization (`offdiag_manifests`, not analyzed; step 7
  decision 2). Their g15 timing is 0.409226 us (the archived 0.4135 was the old formula).
  The July sets were converted again with their analyzer sign (+1), so `legacy` is gone.
  **Next:** the 37 new partial-basis realizations match 1-20 of 35 theory poles with default
  settings: decide whether they are worth a pole benchmark. Execute the Sep10 section in
  `analysis_notebooks/202609_qsim_migration/mbr_disorder.py` and inspect the form factor; run
  the pole benchmarks (T1T3, C, F) on the two complete-basis registry entries; decide the
  Matrix Pencil defaults for a 35-row complete basis. To convert a further data set: add it
  to `tools/build_mbr_dataset_catalog.py`, `pixi run python tools/convert_mbr_catalog.py
  --check <name>`, then without `--check`, paste the printed manifest lines into the builder
  and rebuild the YAML. jonginn still owes the `K_source` column.
- **Loading (issue 5):** `from_manifest` loads each job file with `from_h5file` (no shots) and
  the timing from its `derived_params` attribute only. `experiments/saved_jobs.py` and
  `job_records` are now `tools/legacy_saved_jobs.py`, the raw reader of the frozen converter
  (`tools/migrate_mbr_jobs.py`, `tools/convert_mbr_catalog.py`); the deprecated classes reach it
  through the alias `experiments/qsim/deprecated/saved_jobs.py`. The sidecar `tests/data/job_provenance.json` stays as the job-ID -> path index.
- **Coherence vs Kerr** (2026-10-06): `analysis_notebooks/202609_qsim_migration/kerr_coherence.py`,
  a short library-only example. It replaces jonginn's `decay_investigation.ipynb` (749 code lines
  that re-derived the loader, timing and Hamiltonian; deleted, git keeps it). Theory-relative fit
  `|A| = c |A_theory| exp(-t/T) + floor` per diagonal trace, recorded Kerr, no trace dropped:
  T falls with Kerr and with photons in M1 (g = 15 kHz, n_M1 = 1: 184, 102, 74 us at
  |K| = 3.8, 20.5, 45 kHz; g = 29 kHz, |K| = 52 kHz: 14-30 us). A wrong model also lowers the
  overlap, so T is a lower bound. Matrix Pencil pole widths are not a coherence measure here
  (they include unresolved splitting). **Next:** a closed-pair (StarkCal) run to 100-200 us at
  three Kerr points, n_M1 = 0-3, for a model-free T (section 2 of the notebook takes it).
- **Pole finding**: phases 1 and 2 of
  `docs/qsim/pole_finding.md` are done, fitters C and D sketched (`fitting/qsim/poles/`;
  notebooks in `analysis_notebooks/guan/pole_finding/`). The limit is the data: the 7-1 window loses
  the small gaps for every fitter, and on the August sets row offsets (sigma 0.5-1 kHz) break
  A and B. **C** (B plus one offset per row, calibration prior) removes the offset loss on
  synthetic data (26 of 35 resolved at every sigma, A and B 7-9 at 1 kHz) and is best on real
  august_N3 (multiplet error 0.16; finds the level A and B miss); on august_disorder it gives
  P(r < 0.25) 0.09 vs the model's 0.18 (B's 0.15 was inflated by offset-made false poles).
  None of A-D is good enough on the real data, and the scores do not say why (guan): so first
  find the cause of each miss. Done: `display_pole_fit` (one figure for any fitter's
  `PoleFit`), and the per-level diagnosis (`diagnose_levels`, spec 5.5; notebook
  `analysis_notebooks/guan/pole_finding/level_causes.py`): in the rows, resolvable (Cramér-Rao),
  held (refinement started at the model), found. Result (bounds at the data's decay, 0.005 per
  us): august_N3 is fitter-limited, and C finds all 10 levels; august_disorder/0 has 24 of 35
  levels resolvable (31 if the row offsets were known), of which C finds 19, B 18, A 15; 7-1/0
  is one unresolvable chain. The model is off by 1-2 kHz in places (assumed 0.3). **Next:
  step 3**: the design calculator (Cramér-Rao, spec 5.6; `fitting/qsim/poles/design.py`) says
  the largest gain is free: fit **real amplitudes** (a diagonal row's <b|P|b>), 24 -> 33 of 35
  resolvable on august_disorder/0 at T2 200 us, 19 -> 25 at 100 us. A complete basis and
  whole-number weights add little at equal time; offset calibration matters only with complex
  amplitudes; T2 dominates; the present window (about 2 T2) is right. Fitter F (pursuit with
  real, non-negative amplitudes) finds 1-2 more levels than C on synthetic August data; row
  alignment by rank does no better than C, and even with the true offsets the pencil resolves
  only 22-33 of 35. **The exploration plan `docs/qsim/pole_finding_explore.md`: T0 is done**
  (`gap_score.py`, `fixed_set.py`, `tools/pole_fixed_set.py`, notebook `gap_score.py`; log
  `docs/log/2026-09-29_pole-finding-t0.md`): 80 synthetic cases (August point; September point
  on its recorded grid, timing recovered: dt 0.4278 us, 468 samples, g 29.217 kHz) with
  Cramér-Rao gap bounds, C fitted on all, F on draw 0 / 10 rows. C misses levels (August T2 100
  us, 10 rows: 6-7 of 26 resolvable gaps) and biases P(r < 0.25) low (August 0.01-0.10 vs
  0.184); what it finds is near the bound. F beats C everywhere (mean +3.5 gaps, errors 2-3x
  smaller) but not in the hardest case. **T1 (Hamiltonian fit, `hamiltonian_fit.py`) and T3
  (convex sparse fit, `sparse_fit.py`, cvxpy) are done** (logs `..._t1.md`, `..._t3.md`,
  `..._t1t3.md`): T3 started from T1's offsets (T1T3, about 10 s per 10-row case, no C) equals
  T3 with the true offsets on the subset (draw 0, 10 rows): all resolvable gaps on September,
  17-26 of 20-27 on August, 0 false poles. The August P(r < 0.25) stays low because most small
  gaps there are not resolvable at all (a data limit). Real data: the recorded Kerr is 15-20 %
  too large (T1), and the model leaves 1.8-4x the noise. **Next:** T1T3 on august_disorder and
  august_N3, then on all 80 cases; T3's merge threshold at 35 rows; P(r < 0.25) from partly
  resolved spectra; T2 (weight structure) and T4 (September data; timing route in the T0 log)
  still open. Summed-trace pencil and TLS-ESPRIT only as checks inside it. Still open: C's analytic
  Jacobian (slow), C on benchmark 2 and the new registry entries (guan converts jonginn's
  logs); D rework or drop. Freezing a fitter and switching `MBRDisorderEnsembleExperiment` wait
  for that. Benchmarks run serially (parallel fitter-A workers crash on pippin, 0x80000003). The
  current Matrix Pencil's three known defects stay as strict xfails. Record:
  `docs/log/2026-09-28_pole-finding-diagnostics.md` (plan and reasons),
  `docs/log/2026-09-28_pole-finding-phase1.md`.
- **Physics audit** (a separate stage, not started): the numerical baselines pin the current
  numbers and must pass (until 2026-10-05 they were `xfail(strict=False)` and could not fail).
  A pass does not mean the physics is checked. Known open questions: the disorder theory differs by up to 0.3 kHz from the theory saved with
  the August jobs; the 7-1 jobs record other selected occupations than a re-plan gives in 14 of
  19 realizations.

## Entry points: the notebooks

`analysis_notebooks/202609_qsim_migration/` and `analysis_notebooks/guan/pole_finding/`.

| Notebook | State | Last check |
|---|---|---|
| ana `mbr.py` | N=3, self-Kerr, Aug 15-17 reproduction; canonical-flow cells (step 9B) | analysis suite passes, smoke profile (2026-09-27; xfail cell 18 is the known disorder-theory difference) |
| ana `mbr_disorder.py` | historical 7-1 + complete-basis Sep10 ensemble, optional IQ refit | Oct 5 static checks pass; new Sep10 section needs mounted-data execution |
| ana `dormant/` | moved-out or old code; loads, not maintained | none |

How to check:
- `pixi run pytest` (about 1300 tests; more than 2 min off-host, as some tests read the data
  mount). Matrix Pencil alone: `tests/test_matrix_pencil_*.py`, a few seconds, no mount;
- `pixi run python tools/run_qsim_suite.py --suite analysis` (offline, on the prod data tree).

## Code map

- `theory/qsim/` (models): `central_boson` (`fixed_n_hamiltonian`, was
  `fitting/qsim/mbr_hamiltonian`), `agp`.
- `fitting/qsim/` (about 2.8 kloc, pure functions): `matrix_pencil` (settings are
  `MatrixPencilSettings`; the FFT of its fits is `mbr_spectrum.local_spectrum`), `mbr_spectrum`,
  `agp`, `mbr_phase`, `mbr_reconstruction`, `mbr_propagator`, `mbr_disorder`,
  `level_statistics`, `calibration` (step 9C); `poles/` (about 1.1 kloc): the pole-finding
  fitters and benchmarks (`docs/qsim/pole_finding.md`).
- Old jobs reach the new classes only through `tools/migrate_mbr_jobs.py` (frozen; all catalog
  sets are done). Converted sets:
  `C:\experiments\<exp>\converted_data\` and `assembled_data\`. Dataset ID lists:
  `analysis_notebooks/datasets/mbr_datasets.yaml`.

## Docs: which are current

| Doc | Status |
|---|---|
| `docs/qsim/theory_package.md` | the `theory/` package: rule, conventions, contents (current, 2026-10-24) |
| `docs/qsim/pole_finding.md` | pole finding method and benchmark (draft; phase 1 done, 2026-09-28) |
| `docs/qsim/pole_finding_explore.md` | pole finding: the plan of parallel exploration tasks (2026-09-29) |
| `docs/qsim/pole_finding_recap.md` | pole finding: recap of every method, what it was tested on, performance; figures (2026-10-03) |
