# 2026-12-08: MBR data set notes, gap A, and a stage list per MBR kind

Claude, for guan (overnight, approved). Branch `worktree-agent-a540061f9f2378dee`, from `theory`
at `1d303b2`.

## Done

- **MBR notes.** The 25 data sets of `analysis_notebooks/datasets/mbr_datasets.yaml` already had
  notes in the vault: a Claude session made them on 2026-12-04, with no script in the repo (20 in
  `Lab/datasets/MBR/`, 5 in `Lab/datasets/HamTomo/`). `datasets.base` already had "MBR current"
  and "HamTomo current". So nothing was written to the vault.
  `tools/migrate_mbr_dataset_notes_20261208.py` is the record: it plans each note from the
  catalog, writes only missing notes, and its dry run prints how each existing note differs from
  its plan. The write path was run against an empty test vault in the scratchpad: 25 notes, with
  the same jobs, dates, bias and hardware config as the real ones. Section "MBR notes" in
  `docs/dataset_notes.md`.
- **Gap A.** `AssembledExperiment.from_h5file(path)`: the saved arrays, the decoded attributes,
  and the manifest's job IDs, notes and parameters, with no job file opened.
  `vault_datasets.load(key)` uses it for the MBR classes. Test
  `tests/test_assembled_from_h5file.py` (temp folder, the job files deleted before the load).
  Mutation checks: with `job_ids` not read, 1 test fails; with a load through `from_manifest`, 2
  tests fail.
- **Real files**, one data set per kind, and a stage list per kind: `docs/qsim/mbr_dataset_stages.md`
  (proposal).

## Found

- The planned notes differ from the real ones: catalog `quality: concern` is `test` in the vault
  (guan's mapping for tonight says `bad`): `august25_N3`, `august19_disorder_K44_g18`,
  `august27_disorder_K20_g15`. `september_N3` is `part`, `august_quickplot` is `test`. The 4
  orthogonality sets and `august_N1_propagator` are in project `HamTomo` with status `bad`
  (taken before the encoder pad). The notes have no `K_source` (all `?`), `floquet_config` or
  `folder`. Not changed: a note is never overwritten.
- `vault_datasets.manifest_properties` hangs on an MBR manifest: it takes a phase pair
  `JOB-A+JOB-B` as one job ID and walks every data root for it (killed after more than 2 min). So
  `tools/dataset_notes.py refresh` must not run on an MBR note. Not fixed (the fix changes an
  existing function in `vault_datasets.py`).
- The `floquet_config` of the catalog is not always the one in the job files: `july_N1` names
  `CFG-FL-20260717-00028`; its first job records `CFG-FL-20260722-00001`.
- Two manifests have the save name `260924_163516_MBRSpectrumExperiment` (`august_N3` and
  `august_quickplot`, in two folders). Only `august_N3` has it as an alias.
- `tools/dataset_notes.py check --project MBR`: 14 notes to fill in (Results is a placeholder),
  no manifest missing. With `--folders`, the 156 parts and calibration sets have no notes, as
  designed.
- On this branch 27 tests of `test_mbr_{disorder_ensemble,ham_tomo,orthogonality,stark_cal,time_trace}.py`
  error, and one fails. The cause is older than today (checked without the change for
  `test_mbr_time_trace.py` and `test_mbr_stark_cal.py`): `tools/migrate_mbr_jobs.py` calls
  `save()` without the `name` that `save()` needs since the named saves.
- Load times (Mac, NAS over SMB): `from_h5file` 0.4-1.6 s for every kind; `from_manifest`
  2.2 s (`july_N1`), 6.5 s (`september_N3_orthogonality`), 8.0 s (`september_N3`), 30.2 s
  (`august_disorder`).

## Next

- guan: the status of the 3 `concern` notes (`test` or `bad`), and if the catalog fields go into
  the notes.
- guan: the stage proposal; then per-class `from_h5file` that rebuilds `data` (part 1 of the
  proposal).
- Fix `manifest_job_ids` for `JOB-A+JOB-B` pairs; fix the `save()` calls in
  `tools/migrate_mbr_jobs.py`.

## 2026-12-09: guan's answers; properties filled

- The status of the 3 `concern` notes stays as it is until the MBR chain has figures and guan
  can check the claim against the data.
- The missing catalog properties are added to all 25 notes
  (`tools/migrate_mbr_dataset_notes_20261208.py --fill --write`; a property that is set is never
  changed): `g_catalog_khz`, `folder` (from the manifest path where the catalog has none),
  `floquet_config` and `kerr_source`. `kerr_source` is empty: jonginn fills it in.
- `floquet_config` comes from the job records (`tools/legacy_saved_jobs.job_records`), not the
  catalog. All jobs of each data set used one version. In 8 of 19 data sets the catalog names
  another version. In 7 the two versions have the same values (`july_N1`, `july_N2`,
  `july_N1_early` mixed up; `sep10_full_K3p6_g29p2`, `sep01_pairs_K44_g15`,
  `sep02to04_pairs_K3p6_g15` one number low; `sep07_pairs_K52p3_g29p2` 2 cross phases differ by
  0.01-0.03 deg). For `diagonal_disorder_71` the catalog names the config of
  `august27_disorder_K20_g15` (CFG-FL-20260825-00097); the jobs ran with CFG-FL-20260828-00122,
  with other swap frequencies, gains, lengths and phases (63 values). Do not take Floquet
  parameters from the catalog.
- Stage proposal accepted for now. The figures go through each class's `display()` methods and
  one `stage_figures(expt)` hook per class (as AGP), no new signatures per project. J0 (the
  conversion) is done; its figure only checks the seams. J1 needs the 4 `Pe` traces of each
  row, which the top-level file does not keep: store them there, as the AGP scan stores its
  populations.

## 2026-12-09: MBR spectra rebuilt with every stage; figures on the notes

- `MBRSpectrumExperiment` keeps the readout inputs (`avgi`, Ig/Ie, `Pe`, reps), the played
  correction, the theory and the calibration phases in its top-level HDF5. `from_h5file`
  rebuilds `data` and checks that the saved spectrum follows from the saved `A`; `display()` and
  `stage_figures()` work from the file alone (`1a8b7db`).
- `tools/rebuild_assembled.py` (any class with `rebuild_settings`) and one write rule for all
  rebuilds, `assembled_data.replace_in_roots` (`046af31`).
- All 9 spectrum data sets rebuilt in place (`july_N1`, `july_N1_early`, `july_N2`,
  `july_N2_supplement`, `july_N3`, `august_N3`, `august_quickplot`, `august25_N3`, `august28_N1`):
  saved arrays equal to about 3e-16; the old files are in `assembled_data_old_20261209/`. Only
  slab has them, except `august_quickplot` (pippin and slab). Each note has 5 stage figures
  (readout, quadratures, time domain, local spectra, sum); all are `as_acquired`, so there is no
  phase-frame figure.
- Seen in the figures: `july_N1` rows M1 and S7 peak at about -20 kHz, the theory at -14 kHz
  (the other 3 rows agree). The N = 3 traces decay in about 200 us; the theory has no loss. The
  FFT of a trace sampled every k cycles is folded into +-1/(2 k T); the old `display_result` LDOS
  panel draws the levels unfolded, outside the plot.
- `tools/migrate_mbr_jobs.py` names its saves (`converted_<first old job>`): the 21 MBR test
  errors are gone. Golden baselines re-blessed for the 6 new readout fields only.
- Next: the disorder ensembles (their parts are spectra), stark_cal, orthogonality, propagator.

## 2026-12-09: disorder ensembles rebuilt; Matrix Pencil poles depend on the machine

- `MBRDisorderEnsembleExperiment` keeps each part's arrays and the level match in its HDF5;
  `from_h5file` checks the match and the gap ratios (`b9ca0e6`). 8 of 10 ensembles rebuilt in
  place with every saved array equal (relative change at most 2e-13), with 9 stage figures each:
  `august_disorder`, `august19_disorder_K44_g18`, `august27_disorder_K20_g15`,
  `diagonal_disorder_71`, `sep01_pairs_K44_g15`, `sep05_pairs_K3p6_g30`, `sep07_pairs_K52p3_g29p2`,
  `sep10_full_K3p6_g29p2`.
- Not written (the tool refuses a changed result): `sep02_pairs_K20_g15` (r = 2) and
  `sep02to04_pairs_K3p6_g15` (r = 5, 13). In each of these realizations one of 35 poles is
  elsewhere (for example 29.27 kHz saved, -160.96 kHz on the laptop); the other 34 agree. The
  input A, the settings and `fitting/qsim/matrix_pencil.py` (blob `c1c5681`) are the same.
  Checked: the fit alone on the same A gives the saved poles on pippin (Windows 11, numpy 1.26.4)
  and the other pole on the Mac (macOS arm64, numpy 1.26.4); each machine repeats its own result.
  So the cause is the floating-point numerics of the machine (the linear-algebra library), in a
  fit that asks 35 poles of 6 to 9 rows. The pooled means move by at most 0.002 (SEM 0.016 to
  0.033).
- Consequence: a pole that moves with rounding is not a measured level. Pole extraction is
  fragile in general; fixing it (for example a pole-stability check under small perturbations or
  bootstrap draws) is out of scope for this work (guan, 2026-12-09). The 2 files keep their
  pippin-made poles and have no stage figures.

## 2026-12-09: calibration set, orthogonality and propagator rebuilt

- `MBRCalibrationSetExperiment` (`ab49672`): the file keeps the readout (`avgi`, `Pe`, Ig, Ie,
  reps) and the per-point phase fit (`return_phase`, `phase_fit`, `valid_mask`,
  `relative_return`); `from_h5file` fits the phases again and checks them. `september_N3`
  rebuilt (every saved array equal), 4 figures: readout, quadratures, phase fit, summary. In
  the summary the theory M1 self-Kerr phase is about 1 deg/cycle; the measured phases (-89 to
  +85 deg/cycle mod 180) are the Stark shifts, for which there is no theory here.
- `MBROrthogonalityExperiment`: the file keeps each column's readout; `from_h5file` checks the
  raw matrix against `Q0 - i Q90` of the saved Pe and the normalized forms against the raw
  matrix (`matrix_stages`, also used by `analyze`). The 4 zero-cycle matrices rebuilt (equal),
  3 figures each: readout, raw matrix with the diagonal against the ideal 1, `display()`.
- `MBRHamTomoExperiment`: the file keeps each part's readout (`part_*`), the analysis phase and
  the couplings; `from_h5file` checks the raw matrices and the matrices. `august_N1_propagator`
  rebuilt (equal), 5 figures, among them `|M_q|` divided by the diagonal contrast of `M_0`
  against the N = 1 star propagator at zero detuning: at q = 20 the M1 return is 0.02 (theory
  0) and M1 goes to the 4 storage modes with 0.48 to 0.53 each (theory 0.50).
- A file with the tomography (made with a calibration set: the new HamTomo files of 2026-11-30
  to 12-04) is refused by `rebuild_settings`, as the finite-difference cycles are not saved.
  Those files are not touched.

## 2026-12-09: the 18 HamTomo files rebuilt with the tomography stage

- Every HamTomo file (2026-11-18 to 12-04; all measurements done) has q = [0, s, 2s], so the
  defaults of `analyze_propagator_dynamics` (finite difference at [0, s, 2s], eigenphase at s)
  are the settings that made them: a rebuild gives every saved array to 4e-15. The earlier
  refusal in `rebuild_settings` was too careful; it now returns the saved `eigenphase_cycle`
  (and `finite_difference_cycles` once a file records it).
- The file now keeps the calibration's q = 0 self-returns (the only calibration input of the
  tomography), the detunings and the M1 Kerr; `from_h5file` runs the tomography again from the
  file alone and checks it (`17c188b`). 8 figures per note: readout, the 3 matrices, theory,
  endpoint normalization, spectrum, `display()`. The theory is now `exp(-i 2 pi H q T)` of the
  fixed-N Hamiltonian (`theory_hamiltonian`, `theory_propagator`) for every N, with the saved
  detunings and Kerr; `august_N1_propagator` figures redrawn with it.
- The first rewrite run wrote only `20261130Neq1pilotexpt`: I edited a doc during the run, and
  the tool refused the dirty tree for the other 17. Committed, ran again: all 18 written to
  pippin and slab (old files in `assembled_data_old_20261209/`).
- Seen in the figures, rms of `|M_q|/sqrt(c_i c_j) - |U_q|` at the largest q: 0.02 to 0.06 for
  16 of 18. Outliers: `20261204_1135_n1_check` 0.34 (M1 return 0.92 at q = 20, theory 0: M1
  does not go to the storage modes, unlike `20261204_1135_2026-12-04-131221_n1_check` of the
  same day, 0.05) and `20261203_2258_dis_n3_w60_check` 0.13 (the other two W = 60 checks: 0.05).
  The semigroup residual `|M_2s - M_s M_0^-1 M_s|/|M_2s|` is 0.1 to 1.1: the model
  `M_q = D U_q E` with fixed D, E does not hold well for most files; so the finite-difference
  and eigenphase spectra differ (figure "spectrum").

