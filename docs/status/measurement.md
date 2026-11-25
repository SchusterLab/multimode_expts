# Where things stand: qsim measurement

**Last updated: 2026-11-23** (MBR encoder pad for off-diagonal elements; heralded sequential disorder ensembles and AGP metric as of 11-16; `FStateHoldExperiment` and Floquet timing check as of 11-13; sequential readout as of 11-05; single-shot g/e/f and `readout_cfg` as of 10-29; M1 Fock prep as of 10-28; AGP analysis and `theory/` as of
2026-10-24; the others as of 2026-10-06 and not re-checked). Theme: measurement code
(`experiments/`, `measurement_notebooks/`, calibration). Branch `guan`, worktree
`C:\python\multimode_expts_guan`; it goes to `main` when it passes validation. This file is
overwritten at the end of each work session on this theme; git keeps the old versions.
Cross-theme items and the branch rules are in `docs/STATUS.md`.

## What is next

- **MBR off-diagonal elements need `encoder_pad_us` (2026-11-22, branch `hamtomo-pad`).**
  Jobs with initial != final occupation (`MBROrthoColumnExperiment`, off-diagonal
  `MBRTimeTraceExperiment`) had a timing phase omega_j L_i that broke Hamiltonian tomography.
  `MBRRamseyProgram` now takes `encoder_pad_us` (default 0: unchanged), planned by
  `mbr_campaign.encoder_pads_us`; test `tests/test_mbr_encoder_pad.py`. **Next:** let
  `MBROrthogonalityExperiment` and the TimeTrace sets set the pads themselves (now the scripts add
  them per job: `measurement_notebooks/guan/20261122_ham_tomo_dimer_0p25mA.py` cell 12). Record:
  `docs/log/2026-11-22_mbr-encoder-pad.md`; physics: vault note
  `Lab/guan/HamTomo/HamTomo - off-diagonal phase and the encoder pad.md`.
- **Heralded sequential disorder ensemble (2026-11-16, local implementation).**
  `experiments/qsim/fock_population_sequential_ensemble.py` composes the existing
  preparation and DMEM Program chains with readout-only mixins. Diamond
  inheritance was removed at jonginn's request: each concrete class has one
  Program/Experiment family, and mixins have no Program parent. Original
  labels retain (time, realization, mode), with a shared preparation-herald
  mask and saved normalized patterns at W=0. Ordinary heralded sequential
  classes provide the walk check without a DMEM table. The existing sequential
  pulse bodies are extracted into `SequentialMultiparityProgramMixin`, alongside
  full-shot decoding and virtual lane layout. The small ensemble acquisition/data
  shaping methods are adapted in the sequential Experiment to avoid a second
  Experiment parent; their docstrings name the copied source and reason.
  `HeraldedMultiParityConfusionMatrixSequentialExperiment` adds matched heralds
  and a vacuum dummy readout while inheriting the per-step calibration statistics.
  `agp_sequential_ensemble.py` assembles one occupation union per W and saves
  the local-control metric, K/W metric, eigenvectors, errors and separate theory.
  Notebook: `measurement_notebooks/jonginn/agp_sequential_ensemble_measurement.py`,
  with the familiar calibration/walk/acquisition/display/reload cell order.
  The old acquisition paths and notebooks remain available. No remote files or
  hardware were modified. Validation after removing diamonds: 94 tests pass
  (two old missing-firmware mock tests deselected); base initialization occurs
  once and the six extracted pulse methods have identical ASTs. Functions are
  at most 71 lines. Record:
  `docs/log/2026-11-16_sequential-ensemble-agp-metric.md`.

- **Disorder-ensemble AGP (2026-11-16, local implementation).** New
  `experiments/qsim/fock_population_ensemble.py` adds an inherited population
  Program/Experiment: one DMEM frequency-table row per hardware repetition,
  with the same ordered table reused across Fock states and time points.
  Existing preparation, optional prep heralds, ordinary multiparity readout,
  and Floquet modules are retained. Raw JOB HDF5s preserve the original
  detuning vectors, frequency words, shot IDs, labels, rejection masks, and IQ.
  Initial scope: preloaded hardware loop, one round, one table fitting DMEM.
  Ensemble-specific checks are in validate_ensemble_config(); initialize()
  calls it before parent setup using the attached calibration dataset and
  board configuration. Backend resource checks remain delegated.
  English comments trace MHz detunings through DDS words, DMEM, registers,
  and pulse commands; DMA upload flattens the table in row order and delegates
  buffer conversion to the existing driver.
  Register-number selection is distinguished from runtime pointer increments.
  Frequency-table rows call the existing _detuned_floquet_pulse_args() directly;
  no separate frequency-addition or DDS-modulo formula is maintained here.
  The extra frequency-to-integer-to-MHz metadata conversion was removed;
  theory uses the original saved detuning vectors.
  Notebook: `measurement_notebooks/jonginn/agp_ensemble_measurement.py`.
  Core cells now follow agp_measurement.py's order, tags and variable names:
  station/defaults/runners, confusion, ordinary walk/theory, AGP settings and
  display, assemble and reload. Ensemble pattern/planning cells are the additions.
  AGP_DIRECTIONS is a list; notebook planning, acquisition and reload iterate
  directions separately, passing a scalar direction to each scan as before.
  Before the AGP batch, separate cells display the confusion calibration and
  acquire an ordinary M1/all-storage quantum walk with detunings zero, using
  the existing population runner. The notebook's ordinary walk cells call the
  existing theory functions with recorded timing/couplings and supplied Kerr.
  Pattern generation matches occupation_chaos_mechanism: Gaussian draws,
  storage-row mean subtraction and unit-RMS normalization; the hub is excluded.
  Validation: 80 targeted ensemble/AGP/phase tests pass, including mock
  acquisition and fixed-disorder pulse-parameter/scheduled-time equivalence.
  **Next:** device pilot for runtime timing and data; no hardware jobs submitted.
  Record: `docs/log/2026-11-16_agp-disorder-ensemble.md`.

- **|f,n> hold scan in one job (2026-11-13, `docs/log/2026-11-13_f-state-hold-experiment.md`).**
  New `experiments/qsim/f_state_hold.py` (`FStateHoldProgram`, `FStateHoldExperiment`) and
  estimators `fitting/qsim/f_hold.py`: g/e/f reference clouds plus every (n, wait) hold point
  in one job, nearest-cloud assignment with the 3x3 correction, one decay fit per n, and nu_n
  from the config. It replaces the one-job-per-point holds of `yoko450ua_calibration.py`
  (cells 8-11) and does part of that script's gap item 3 (corrected g/e/f populations after a
  prepulse, for these points only). Tests: `tests/test_f_state_hold.py` (mock run included).
  Notebook: `measurement_notebooks/guan/20261113_tls_recheck.py`. First device job ran
  (JOB-20261113-00259). Same day: `fitting/qsim/f_postselect.py` (multiparity shots with the
  qubit in f) and `experiments/qsim/fock_prep_herald.py` (`FockPrepHeraldExperiment`: heralds or
  qubit resets in the M1 ladder); tests `tests/test_fock_prep_herald.py`; analysis notebook
  `analysis_notebooks/guan/20261113_f_postselect.py`. Population jobs can play a herald after
  the prep now (`ExptProgram=FockPrepHeraldProgram`, `prep_herald="end"`). **Done 2026-11-14**
  (`docs/log/2026-11-14_herald-cut-in-analysis.md`): the herald cut is in the multiparity analysis
  (`multiparity.herald_keep`; `FockPopulationExperiment` with `prep_herald` "end" or "each" keeps
  only the shots whose heralds read g), and `HeraldedConfusionMatrixExperiment` is the confusion
  matrix with the same herald, as one job. Switch `HERALD` in
  `measurement_notebooks/jonginn/agp_measurement.py`. **Next:** the first device run at 0.25 mA;
  the f cut as an option of the multiparity analysis (Q is in the files).
- **tProc timing check for Floquet trains (2026-11-13, `docs/log/2026-11-13_floquet-instruction-timing.md`).**
  New module `experiments/floquet_instruction_timing.py`: after a Floquet train is emitted, it
  warns if the tProc needs more clocks to issue the pulses than the slots last, so that pulses
  start late. The clock counts and the timed FIFO depth are read from the qick firmware source
  (`../qick/firmware/ip/axis_tproc64x32_x8_v1/src/`). Called in
  `_play_scramble_with_phase_offsets` and `_play_m1s_frac_train` (`floquet_train.py`). Not
  checked: programs with their own Floquet loop (for example `SidebandScrambleProgram`), and
  error amplification. Open: confirm the model on the device.
- **Sequential Fock population readout (2026-11-05).** New module
  `experiments/qsim/fock_population_sequential.py`: an independent analysis mixin,
  `FockPopulationSequentialReadoutProgram` and `FockPopulationSequentialReadoutExperiment`.
  Use `readout="multiparity"`, `ro_stors=[0, ...]`; all measurements are completed inside
  the new multiparity implementation, and the new Program's outer measurement hook is a no-op.
  Both Ramsey stages, conditional phases, measurements and qubit feedback are now defined
  locally; no legacy multiparity, parity-reset or measurement wrapper is called by this block.
  The legacy measurement prefix is restored: readout register initialization precedes
  the first Ramsey, and `sync_all(10)` precedes every second-bit measurement.
  Analysis writes probabilities, moments, errors, lane metadata and optional step-specific
  corrections into `self.data` for normal HDF5 saving. Separate calibration class
  `MultiParityConfusionMatrixSequentialExperiment` measures `(4, 4, steps)` matrices in
  one prepared-occupation sweep/JOB; raw shots, target counts and preparation metadata
  are saved with the matrix. The earlier `calibrate_readout_steps` helper is removed.
  `agp_sequential.py` now gives each W Experiment a native `directions` list and
  one union of sequential JOB children. The usual `acquire()` measures each
  required occupation once; no additional acquisition API or per-direction
  Experiment objects are used. Analysis directly calls the existing fitting and
  theory functions and stores results with a direction axis in `self.data`.
  Correlations are (direction, cycle), AGP is (direction, cutoff), and the scan
  prepends W. One W HDF5/manifest contains all requested directions and references
  the original JOBs. Kerr C2 is NaN when storage C2 rows are present.
  N=3: S7 needs 15 JOBs/W, S4+S7 needs 25, Kerr+S7 needs 19, all five need 35.
  The optional walk notebook overlays prepared-state population theory using
  inline evolution, as in the reference notebook and requested by the user.
  The 37 sequential tests pass; walk theory cells also pass on a local JOB copy.
  Legacy AGP/base/pulse code and pippin remain unchanged.
  Readout configuration and calibration metadata use plain lists and explicit
  loops; `tile`, `repeat` and `atleast_1d` are removed from the new code/tests.
  Arrays use explicit zero initialization; calibration rows use ordinary
  `start:stop` indexing instead of a separately constructed `slice` object.
  Notebook `measurement_notebooks/jonginn/agp_sequential_measurement.py` follows the
  reference notebook's two-runner pattern and uses the new AGP subclasses.
  Existing Python modules are unchanged. **Next:** user review and hardware validation.
  New tests cover calibration, numerical agreement, raw-source preservation, named
  saves/reloads and interrupted-W recovery, with mock pulse compilation.
  Record: `docs/log/2026-11-05_sequential-fock-readout.md`.
  Follow-up: `docs/log/2026-11-05_sequential-multiparity-agp-review.md`.
  Implementation: `docs/log/2026-11-05_sequential-agp-calibration-notebook.md`.
  Naming review: `docs/log/2026-11-05_sequential-agp-readability.md`.
  Direct arrays: `docs/log/2026-11-05_sequential-agp-direct-arrays.md`.
  Export removal: `docs/log/2026-11-05_sequential-readout-remove-mode-export.md`.
  Plain lists: `docs/log/2026-11-05_sequential-readout-plain-lists.md`.
  Legacy timing: `docs/log/2026-11-05_sequential-readout-legacy-timing.md`.
  Shared directions: `docs/log/2026-11-05_sequential-agp-shared-directions.md`.
- **Single shot: g/e/f analysis and `HistogramExperiment.readout_cfg` (2026-10-29,
  `docs/log/2026-10-29_singleshot-gef-readout-cfg.md`).** Gap items 1-2 of the yoko450ua
  script are done; `experiments/readout_calibration.py` is deleted and every notebook uses the
  two-line postprocessor. **Next:** gap item 3.
- **M1 Fock 2/3 prep is limited by |f,n> -> |g,n-1> decay (2026-10-28).** Physics: vault
  `Lab/guan/AGP/2026/10/2026-10-28.md` (Day summary); configs, code findings, decisions:
  `docs/log/2026-10-28_fock-prep-f-decay.md`. **Next:** the short copyable notebook for jonginn
  and the module-gap note (script `measurement_notebooks/guan/yoko450ua_calibration.py`, last
  cell); jonginn's calibration notebooks write the f0-g1 length only to the ds_storage `M1` row.
  Tooling for these sessions: `docs/lab_workflow_tooling_spec.md` (A-D built 2026-10-29,
  `docs/log/2026-10-29_session-tooling.md`), workflow:
  `docs/measurement_session_workflow.md` (draft).
- **Error amplification: `analyze()` gets `state_fin` from the pulse type, `periodic=False` by
  default (2026-10-24, `docs/log/2026-10-24_error-amp-final-state.md`).** On `main` (commit
  635d2f8); the worker uses it. With custom `pre_sweep_pulse` / `post_sweep_pulse`, set
  `state_fin` in the expt config (else a warning and no fit).
- **Population jobs and AGP data in three layers, on `main` since 2026-10-23**
  (`docs/log/2026-10-23_agp-population-layers.md`). Job: `FockPopulationExperiment` (one state,
  one read mode, a cycle sweep, a few minutes; shots and raw + corrected moments). Assembled:
  `FockPopulationSetExperiment` (a quantum walk, or one W), `CentralBosonAGPExperiment` (one W,
  C_1 and C_2), `CentralBosonAGPDisorderScan` (C_k(W, t) only). No shots above the job; each layer
  has a manifest to the one below and `from_h5file` to look at its own arrays. The 10-17..19
  walks and AGP scans are converted (`tools/convert_fock_population_catalog.py`,
  `analysis_notebooks/datasets/fock_population_datasets.yaml`); the old 7.5 GB outputs are deleted.
  Device check: `measurement_notebooks/guan/agp_layers_hw_check.py` (result in the log).
  jonginn's `agp_measurement.py` uses that path since 10-23.
  **2026-10-24 (`docs/log/2026-10-24_theory-package-agp.md`):** `analyze(mu=[...], t1_us,
  t1_err_us, kerr_mhz)` adds the AGP with shot + calibration errors, local T1 compensation and
  closed-system theory (jonginn's Julia-repo notebook, moved in). The job layer is unchanged.
  **Next (jonginn):** check it against his notebook and work from
  `analysis_notebooks/guan/agp/agp_disorder_scan.py` (see `docs/STATUS.md`).
- **Issue 5 changes on `guan`, not on `main` yet** (`docs/log/2026-10-06_issue5-d72-and-loaders.md`).
  For acquisition code: `floquet_dark_mode_readout.py` (the compatibility shim) is deleted;
  import from the owning modules. Renamed modules: `dark_mode_scramble.py` (was
  `mbr_spectroscopy_program.py`), `broadband_ge_validation.py`, `man_stor_multiparity_chevron.py`.
  `MBRJobExperiment.from_h5file(..., load_shots=False)` exists; saved MBR jobs need their
  `derived_params` attribute (every job since 2026-09-17 has it). `measurement_notebooks/guan/mbramsey.py`
  is deleted. `guan` now also holds all of `qsim-analysis` and `job_id_sorting_out`.
  **Next:** when the device is idle and the `main` checkout is clean (it has other sessions'
  uncommitted edits, including `job_server/worker.py`), merge `guan` into `main`; users restart
  kernels once.
- **The Program and Experiment tree refactor (steps 10A-10G) is done and on `main`**
  (`docs/qsim/program_tree_plan.md`; record in `docs/log/2026-09-29_10g-device-check-and-merge.md`).
  10G on the device: every changed Program type ran with no errors (calibration notebooks, MBR
  StarkCal, TimeTrace, OrthoColumn). The Stark-phase sign changed from 09-28, but with the same
  config the Program ASM and the analysis are unchanged: the device drifted.
  After the merge, on `main`: the calibration notebooks and MBR section 0 ran locally with no
  errors and the same values; a worker started from SSH (18:44) ran MBR section 0 through the
  queue as `JOB-20260929-00087` (StarkCal) and `-00088` (TimeTrace), both completed. That
  worker is stopped: start the worker from the RDP desktop (Ctrl-C cancels a job there).
- **Jonginn notebook migration is complete locally** (Guan requested completion using
  Jonginn's issue 7 answers). Full fixed-N basis and RMS disorder are the new campaign
  defaults, with explicit custom subsets. Single-shot recalibration runs before each
  occupation by default, updates active-reset settings, and records calibration provenance
  in subsequent job HDF5 metadata. The five legacy notebooks, obsolete migration tool,
  decoder-mode N=2 analysis notebook and notebook-test exceptions are retired.
  Optional offline IQ refitting is preserved in modules; it cannot repair stale active reset.
  Decisions and destinations: `docs/qsim/notebook_migration_completion.md`.
  **Next:** review and merge `guan` into `main`, then check one interleaved single-shot/MBR
  pair on hardware. No prod files or config versions were changed in this session.
- **September branch sync is done:** main/guan were pushed and main merged into
  qsim-analysis on Sep 29 (`docs/log/2026-09-29_branch-sync-after-merge.md`). New local
  migration changes still need publication/deployment.
- **The `readout` key** (since 10D): `readout='qubit'` (default), `'parity'`, `'multiparity'`,
  `'wigner'`, `'slow_pi_ge'`; `postpulse` keeps its meaning (decoding, incl. f0-g1 for
  `'qubit'`). A qsim Program refuses `perform_wigner`, `parity_readout`,
  `multiparity_readout` and `slow_pi_ge_readout`, even when false, and
  `post_select_pre_pulse=True`. `tools/migrate_readout_flags.py` moves a notebook to the key.
- **Device physics:** the calibration steps need the manual check (data not meaningful on
  09-28 and 09-29: MBR orthogonality diagonal 0.04-0.15, off-diagonal power up to 2.7x). The
  full MBR smoke run is long: section 1 alone is 35 jobs of ~2 min.
- **Flat `experiments` namespace** (guan, a separate session): it keeps the last class of a name
  without a warning. 16 older clashes outside qsim, one in qsim (`SidebandScrambleDarkProgram`,
  live vs deprecated; waits for jonginn). Details in `docs/log/2026-09-29_program-tree-plan.md`.
- **Analysis theme:** `tests/test_matrix_pencil_regression.py` fails 3 cases
  (tolerance 1e-12; details in `docs/log/2026-09-29_program-tree-plan.md`).
- **Test setup:** a new worktree needs `configs\versions` (a junction to main's folder), or
  about 34 tests fail on the config archive.
- **`main`:** `ErrorAmplificationExperiment.analyze` fits frequency and gain scans with
  `periodic=True` (biased near scan edges; `docs/qsim/mbr_step9_plan.md` 0.4). Fix the default
  on `main` for every user, then cherry-pick; then the Floquet error-amp postproc can drop it.
- **jonginn:** `docs/qsim/mbr_step7_plan.md` section 7 (still open); step 8's removal of the
  `'decoder'` mode and `floquet_phase_calibration.py`; step 9's consolidation of the Floquet
  calibration on the preloaded flat-top; the Stark-phase "not dividing" TODO.
- **Config database:** the mock-acquisition tests of the calibration notebooks need it (the API
  tunnel, or a `jobs.db` copy made on pippin; not the live file over SMB).
- **guan + jonginn:** delete `experiments/qsim/deprecated/` and the `dormant/` notebooks, or
  rewrite what is still needed.

## Entry points: the notebooks

`measurement_notebooks/202609_qsim_migration/`.

| Notebook | State | Last check |
|---|---|---|
| meas `mbr.py` | new MBR classes | mock dry run passes (2026-09-27) |
| meas `mbr_tomography.py` | new MBR classes | mock dry run passes up to `analyze_shared_step` (mock data gives a singular M_0; expected) |
| meas `mbr_disorder.py` | full basis / custom subsets, RMS, interleaved readout calibration | 2026-10-05: local planning, ordering, static and mock-acquisition checks pass; hardware pair pending |
| meas `multiphoton_calibration.py` | autocalibrate pattern (step 9C) | dry run `--keep-going`: 9 mock/pinned-config failures, fewer than before |
| meas `floquet_calibration.py` | preloaded flat-top only, autocalibrate pattern (step 9D) | dry run `--keep-going`: 1 mock failure (chevron postproc, NaN), as before |
| meas `floquet_displacement_kerr.py` | not touched | dry run: cell 6 fails on mock data (pre-existing) |
| meas `dormant/` | moved-out or old code; loads, not maintained | none |

How to check:
- `pixi run pytest` (about 1500 tests);
- `pixi run python tools/dryrun_qsim_notebook.py <measurement notebook> [--keep-going]` (mock
  station; `--keep-going` lists every failing cell);
- the measurement suite (`--suite measurement --hardware`) needs the real device; first run
  2026-09-28 (see "What is next").

## Code map

### `experiments/qsim/` (38 live modules)
- **The stem** (steps 10B-10F, `docs/qsim/program_tree_plan.md`): one chain of Programs,
  `QsimProgram` (`qsim_base`: the template, the readout modes, `readouts_per_shot`) ->
  `FloquetProgram` (`floquet_train`) -> `DarkModeProgram` (`dark_mode_encoding`), plus
  `QsimRProgram` (RAverager) in `qsim_base`. One sweep driver, `QsimExperiment` (`qsim_base`),
  with `QsimWignerExperiment` (`qsim_base_wigner`) and `MBRJobExperiment` on it.
- **MBR, clean** (about 3.5 kloc; rules and patterns in `docs/qsim/mbr_redesign.md`):
  - job classes, each with its own Program: `mbr_stark_cal`, `mbr_time_trace`,
    `mbr_ortho_column`, on the shared `mbr_ramsey` (`MBRRamseyProgram` on `FloquetProgram`,
    and `MBRJobExperiment`);
  - assembled classes: `mbr_calibration_set`, `mbr_spectrum`, `mbr_orthogonality`,
    `mbr_ham_tomo`, `mbr_disorder_ensemble`;
  - infra: `experiments/assembled_data.py` (manifest + assembled HDF5), `mbr_saved`,
    `mbr_campaign` (the campaign base, mock stations, pinned config sets, `smoke()`).
- **Population and AGP** (2026-10-23): `fock_population` (`FockPopulationProgram`, the job
  `FockPopulationExperiment`, the assembled `FockPopulationSetExperiment`) and `agp` (the
  assembled `CentralBosonAGPExperiment` and `CentralBosonAGPDisorderScan`).
- **Calibration support** (step 9): `multiphoton_swap` (N-photon swap sequences),
  `bare_readout_check`; `floquet_gain_chevron` fits the 2D chevron.
- **Not MBR: leaves on the stem, their insides not cleaned**: `sideband_*`, `kerr`,
  `dark_mode_*`, `cooling`, `cavity_ramsey_flux_excursion`, ... Eight of them no notebook or
  test uses (plan 2.4); their retirement waits for the other users.
- `floquet_dark_mode_readout.py`: deleted 2026-10-06 (issue 5); its users import from the
  owning modules.

### `experiments/qsim/notebook_helpers/` (about 0.2 kloc; about 20 kloc before step 7)
Only `defaults` and `run_mode`: scaffolding for testing this refactor (step 9, decision 0.1).

### `experiments/qsim/deprecated/` (27 modules, about 18.4 kloc)
Moved, frozen, not maintained; each has a header note. Live code never imports it
(`tests/test_no_live_deprecated_imports.py`). Contents: the old MBR classes and programs
(`legacy_mbr`, `encoding_spectroscopy`, `mbr_nphoton_program`, `mbr_propagator`,
`mbr_phase_correction`); off-diagonal / D72 (`mbr_disorder_offdiag`, `mbr_disorder_h5`,
`mbr_spectral_validation`); SFF (`mbr_sff`, `mbr_sff_campaign`) and shot sampling
(`mbr_sampling`), both to be deleted or rewritten; the per-pulse phase calibrations for the
removed `'decoder'` mode (`floquet_phase_calibration`, step 8A4); the hooks of the old
all-envelope Floquet notebook (`floquet_calibration_hooks`, `floquet_bare_readout`, step 9D); the
old versions of ported helpers; older retired code.

## Docs: which are current

| Doc | Status |
|---|---|
| `docs/qsim/program_tree_plan.md` | plan for steps 10A-10G (qsim Program/Experiment tree, `readout` key); approved, 10A next |
| `docs/qsim/mbr_redesign.md` | current spec for the MBR classes (steps 1-7 done; step 8 in its own plan) |
| `docs/qsim/mbr_step7_plan.md` | step 7 plan and record (done); its section 7 questions are open |
| `docs/qsim/mbr_step8_plan.md` | step 8 plan and record (done) |
| `docs/qsim/mbr_step9_plan.md` | step 9 plan and record (done) |
| `docs/qsim/mock_suite_plan.md` | notebook suite design (revised 2026-09-23) |
| `docs/qsim/stage2_notebook_map.md` | stage-2 instructions; history |
| `docs/qsim_refactor_surface_map.md`, `docs/arch_meeting_log.md` | history; `mbr_redesign.md` wins where they differ |
