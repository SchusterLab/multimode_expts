# Where things stand

**Last updated: 2026-12-09** (old analysis notebooks deleted, tag `raqm-paper-notebooks`; pixi to uv; runtime files in `C:\experiments`; QICK daemon as a board service and `uv run mm-infra`; 12-08/12-01: rebuilt analysis files, data set notes, data roots (branch `theory`, merged 12-09); 12-02: nightly NAS backup is a push from pippin; 12-01: descriptions of
branches and worktrees removed: use `git worktree list` and `git branch`; 11-13: M1 Fock prep follow-up; 11-10: `C:\experiments` emptied, test failures, branch clean-up; 11-03: required names for assembled data sets; 10-28: M1 Fock prep item; 10-24: `theory/` package and the jonginn AGP item; AGP layers as of
2026-10-23; the rest as of 2026-10-15). This file holds only what is
shared across themes: the branch rules and the cross-theme items. Each theme has its own status
file under `docs/status/`; read the one for your work. What happened, and why, is in `docs/log/`.
Read the log only if you need the history.

## Themes

Each theme keeps its own status file. This file does not describe which branches and worktrees
exist: `git worktree list` and `git branch -vv` show that, and a written copy goes out of date.

| Theme | Status file |
|---|---|
| Measurement code (`experiments/`, `measurement_notebooks/`, calibration) | `docs/status/measurement.md` |
| Analysis, numerics, fitting (`fitting/`, `analysis_notebooks/`, offline tools) | `docs/status/qsim_numerics.md` |
| Transduction (`experiments/transduction/`, `measurement_notebooks/QEC/transduction_sandbox.ipynb`) | `docs/status/transduction.md` |
| Automated calibration (`mmlab/calib/`, `mmlab/autocal.py`) | `docs/status/autocal.md` |

Rules:
- For work that is not ready for `main`, make a short-lived branch and worktree, and merge it
  back with a normal merge (no squash, no rebase).
- At the end of a session, overwrite the status file of your theme. Change this file only for
  cross-theme items.
- The worker runs only the code in `C:\python\multimode_expts` (`main`).
- Other people's branches are theirs to keep or merge.

## Cross-theme items

- **The environment is uv, not pixi (since 2026-12-09, all users).** In each checkout: `uv sync`
  (needs `../qick`), then `uv run python ...`, `uv run pytest`. The pixi tasks are console
  scripts: `uv run mm-infra`, `mm-lab`, `mm-server`, `mm-worker`, `mm-nameserver`, `mm-monitor`.
  VS Code: select `.venv\Scripts\python.exe` as the kernel (the kernelspecs `multimode-direct`
  and `multimode-local` are deleted). The shared Lab server's spec is `uv-cwd`. A worktree from
  before needs main merged in and `uv sync`; `pixi run` fails there after the merge. On pippin
  `PYTHONUTF8=1` is a user variable. Record: `docs/log/2026-12-09_uv-migration.md`.
- **The runtime files are in `C:\experiments`, not in the checkout (since 2026-12-09, all users).**
  On pippin the config archive is `C:\experiments\config_versions\` and the job DB and worker
  lock are in `C:\experiments\job_server\`; the nightly backup of `C:\experiments` covers them. A
  new worktree needs no link and no `.env` for them. Get the paths from
  `job_server.runtime_paths` (`config_archive()`, `jobs_db()`, `worker_lock()`); do not write
  `configs/versions` or `job_server/jobs.db` into code or notebooks. `experiments.local_env` is
  now `job_server.local_env`. Old worktrees still have a link: see AGENTS.md before you remove
  one. Record: `docs/log/2026-12-09_runtime-paths.md`.
- **The QICK daemon on the board is a systemd service (since 2026-12-09, all users).** Do not run
  the launch cell of the board notebook `QickInstrumentServer_SLAC_Bf5.ipynb`: it now stops if the
  service runs. Check and start everything with `uv run mm-infra status` / `uv run mm-infra up`;
  firmware change: `uv run mm-infra board fw v2` at the start of a v2 slot (Brad, mornings) and
  `uv run mm-infra board fw v1` at its end; it also stops the worker and checks out the matching
  commit in `C:\python\qick`. The worker follows a board restart by itself
  (`MultimodeStation.refresh_soc_proxy`); a kernel with its own real station must call that method
  after a board restart. Docs: `docs/infra_boot.md`, `tools/board/README.md`; record:
  `docs/log/2026-12-09_infra-boot.md`.
- **Analysis files rebuilt in place (2026-12-08, guan with Claude; branch `theory`, merged into `main` 12-09):** a
  top-level analysis HDF5 can be written again by a rebuild tool; the old file moves to
  `<experiment>/assembled_data_old_<YYYYMMDD>/` (rule in `AGENTS.md`). Done for the 9 AGP
  ensemble scans in `agp_sequential_disorder_ensemble/` on pippin and slab. Anyone who reads
  these files gets the new layout (with stages). Record: `docs/log/2026-12-08_dataset-stages.md`.
- **Data set notes in the vault (2026-12-01, guan with Claude; branch `theory`, merged into `main` 12-09):**
  `docs/dataset_notes.md`. The AGP data sets are 34 Obsidian notes in
  `<vault>/Lab/datasets/AGP/`; `load_scan(key)` and `registered_scans()` read them, and
  `analysis_notebooks/datasets/agp_scans.yaml` is deleted. Every machine that loads AGP data by key
  needs `MULTIMODE_VAULT_ROOT` in `.env`. `tools/dataset_notes.py` makes, refreshes and checks
  notes; `Lab/datasets/datasets.base` and `AGP.md` give the tables. Not built: the writer in
  `save()`, which changes `main`, so jonginn must agree first. Record: `docs/log/2026-12-01_dataset-notes-spec.md`.
- **Data roots (2026-11-10, guan with Claude; branch `theory`, merged into `main` 12-09):** old experiment folders are moved
  from pippin's `C:\experiments` to the slabnas copy (`BF5_expts_autosync`); new data lands on
  pippin. One module finds files in all roots: `experiments/data_paths.py` (`locate`,
  `resolve_job_paths`), replacing `job_paths.py`, `data_root()`, `agp.local_path` and the
  transduction `DATA_ROOTS`. Each machine sets `MULTIMODE_DATA_ROOTS` in `.env` (rename
  `MULTIMODE_DATA_ROOT`; the old name is refused). Unset, it is `C:/experiments`. Pippin cannot
  reach slabnas, so on pippin only its own data is found. Record:
  `docs/log/2026-11-10_data-roots-and-scan-h5.md`.
- **Old data moved from `C:\experiments` to the NAS (2026-11-09, all users).** The disk was
  almost full, so the data folders were moved to the Synology NAS: they were already in its
  nightly copy `/volume1/slab/Multimode/BF5_expts_autosync` (checked file by file), and were then
  deleted on pippin. From pippin, `ssh slabnas` reaches the NAS (key auth). On 11-10 the files
  that the tests read were copied back to their old paths (344 files, 2.3 GB, in
  `260818_qsim_spectroscopy`, `260526_qsim_darkmode`, `260814_qsim_encspec`). Other analysis on
  pippin that loads old folders (data-set registries in `analysis_notebooks/datasets/`,
  notebooks) needs its files copied back the same way. New jobs are not affected: the station
  makes its folders again for each job. The nightly backup was paused from 11-09 to 12-02 (see
  the next item). Record: `docs/log/2026-11-10_housekeeping-merge.md`.
- **The nightly NAS backup is a push from pippin (since 2026-12-02, all users).** The Windows
  Task Scheduler task `Multimode NAS backup` runs `tools/backup_to_nas.py` at 00:00 if slab is
  logged on. It copies `C:\experiments` (with the config archive since 12-09), a snapshot of `jobs.db`
  and the retired job DBs to the same NAS folders as before, copy only: files deleted on pippin stay
  on the NAS. The data written from 11-09 to 12-02 (101 GiB) was copied on 12-01/02 (catch-up
  run exit=1 with 5 errors not yet read; exit=0 every night from 12-03). Check the
  summary line in `C:\experiments\backup_daily.log`: the Task Scheduler result is 0 even when a
  run fails. The old NAS pull (`~/bin/pippin_backup.sh` on slabnas) stays off
  (`~/bin/pippin_backup.disabled`): the SLAC jump host does not accept its key. Explainer:
  `docs/data_backup.md`.
- **M1 Fock N >= 2 prep (2026-10-28, all users):** with photons in M1 the qubit f state decays
  to g and loses one photon (|f,n> -> |g,n-1>; ~6 us for n=1 at 0.45 mA, ~20x slower at 0.25 mA).
  Physics: vault `Lab/guan/AGP/2026/10/2026-10-28.md`; record: `docs/log/2026-10-28_fock-prep-f-decay.md`.
  Follow-up 2026-11-13 (summary for all users: vault
  `Lab/guan/AGP/2026/11/2026-11-13_f_state_floor_report.md`; record:
  `docs/log/2026-11-13_f-state-hold-experiment.md`): code for a herald after the M1 prep
  (`experiments/qsim/fock_prep_herald.py`) and for the multiparity f cut
  (`fitting/qsim/f_postselect.py`). 2026-11-14: the herald cut is in the population analysis,
  with a heralded confusion matrix (`docs/log/2026-11-14_herald-cut-in-analysis.md`).
- **Plot style (2026-11-13, all users):** `fitting/plot_style.py` holds the lab palette, the named colors
  (g/e/f states, M1 and S1..S7) and one rc dict. Make a figure inside `with plot_style.context():` instead
  of setting colors, fonts and spines inline. Record: `docs/log/2026-11-13_f-state-hold-experiment.md`.
- **Records (guan, 2026-10-29, being tried):** history and physics go to the Obsidian vault; the
  repo is for code. Draft: `docs/measurement_session_workflow.md`.

- **Assembled data sets need a name (2026-11-03, guan's decision).** `AssembledExperiment.save(name)` (all MBR, Fock population and AGP classes) writes
  `<Class>_<name>.yaml/.h5` and never overwrites; there is no time-stamp fallback. AGP:
  `CentralBosonAGPDisorderScan.acquire(runner, name)` saves W by W. Old notebooks and migration
  scripts are not changed: they ask for a name when they run again (jonginn's
  `agp_measurement.py`: `scan.acquire(...)` and `scan.save(...)`). 43 tests fail until
  `tools/migrate_mbr_jobs.py` and `tools/convert_fock_population_catalog.py` give names (guan,
  separate fix; their fixtures use these tools). The AGP data in
  `agp_k44_first_scan` and `261027AGPlowKerr` are made again under names (old files in
  `assembled_data_old_20261103`). Record: `docs/log/2026-11-03_agp-remeasure-names.md`.

- **For jonginn (from seb, 2026-10-24). Agents: tell jonginn about this item at the start of
  his next session, and help him do it.** Record: `docs/log/2026-10-24_theory-package-agp.md`.
  - Your AGP notebook in the Julia repo
    (`multimode_thermalization_sim/notebooks/jonginn/agp_storage7_mu1_to10_t1_theory_ENTIERLYCODEX.ipynb`)
    is now in the classes: `CentralBosonAGPDisorderScan.analyze(mu=[...], t1_us=..., t1_err_us=...,
    kerr_mhz=...)` gives the AGP with shot + calibration errors, the local T1 compensation and
    the closed-system theory; `display()` (every stage; 2026-11-10), `display_agp()`. It reproduces your notebook's
    numbers to 1e-12. Example: `analysis_notebooks/guan/agp/agp_disorder_scan.py`. Please check it,
    then work from it; analysis that lives only in a notebook has no tests and no record.
  - **New rule** (`AGENTS.md`, `docs/qsim/theory_package.md`): models go in `theory/`
    (parameters -> predictions), estimators in `fitting/`, and `analyze()` calls both. Do not
    write a model or an analysis chain inline in a notebook. `fixed_n_hamiltonian` moved to
    `theory.qsim.central_boson` (your `agp_measurement.py` import is updated).
  - **Breaking:** the scan's `agp_list` / `agp_mu_list` are now `agp` (W, mu) / `agp_mu`;
    `display()` returns `(fig, axes)`.
  - Your uncommitted edits in the `main` checkout were committed as they were (c2f1e9b) before
    the merge.
  - Three AGP tests failed on `main` after the 10-23 commits (Kerr direction n_M1 >= 2,
    `agp_list`, no couplings in the fake jobs); they are fixed.
  - **Physics to check before you use small mu:** C_1 is not connected, so its constant part
    enters the finite-window integral. In the closed-system theory, the window value is 35x (fine
    scan) and 8x (coarse) the infinite-time AGP at mu = 3 kHz, W = 0; about 1 only at
    mu = 10 kHz. The default mu = g L/D is 2.9 kHz. The table is in the log. Your Kerr-direction
    scan (W = 20-200, mu = 10 kHz) now gets `C1_err` and theory too.
  - **Your e^{t/T} envelope (T about 200 us)** is `analyze(t1_us=T)` (`agp_t1`). Compared with an
    exponential DC fit, on the toy model and on the data (`analysis_notebooks/guan/agp/agp_dc_background.py`,
    `docs/log/2026-10-24_agp-dc-background.md`): for your Kerr run it agrees with the fitted methods
    and the closed system within about 10% at mu = 10 kHz; for S7 the envelope lifetime is 240-520 us
    and rises with W, so a fixed 200 us is wrong there (negative at W >= 60 kHz). Fit T per W.
- **`simulation/` deleted (2026-10-24, seb).** The RAQM-era QuTiP notebooks; nothing imported
  them. Git tag `raqm-simulation-notebooks` is the last commit with them. guan: FYI.
- **Old analysis notebooks deleted (2026-12-09, guan's decision).** `analysis_notebooks/RAQM paper/`
  (RAQM paper figures, with their .npy and PDF files), `analysis_notebooks/Old/` and the top-level
  `Qubit_RB`, `active_reset`, `coherence_analysis` and `sideband_analysis` notebooks (no content
  change since 2025), `man1_storage_swap_dataset.csv` (the live copy is in `configs/`),
  `analysis_notebooks/temperature/` and `analysis_notebooks/RAM_paper_results/` (2024-11 to 2025-02). Git tag
  `raqm-paper-notebooks` is the last commit with them: `git checkout raqm-paper-notebooks -- <path>`.
  The files stay in the git history, so the clone is not smaller. Also deleted: the docs
  `job_list_and_nb_labeling/` and `spectroscopy job id compilation/`; jonginn's MBR job vault with
  its plots is now in the vault, `datasets/MBR/_archive/` (linked from `MBR.md`).

- **M1 reset with 3 dump pulses (2026-11-05, guan's decision; all users).** `MM_base.man_reset`
  plays one M-D2 pulse per qubit state at -chi_f, -chi_ge, 0, and it is now the only copy (the
  ones in `QsimProgram` and `SidebandScrambleDarkProgram` are deleted). The offsets need measured
  chi in the hardware config (`CFG-HW-20261105-00040` and later); with the legacy
  `chi_ef = 1.231` the f pulse is at no line. Record: `docs/log/2026-11-05_man-reset-trim.md`.
- **AGP data in three layers (2026-10-23, guan's decision, on `main`):** jonginn's
  `CentralBosonAGPExperiment` and `CentralBosonAGPDisorderScan` are now assembled classes over
  one-state `FockPopulationExperiment` jobs, with no shots above the job. His
  `convert_legacy_agp.py` is replaced by `tools/convert_fock_population_catalog.py`; his
  `agp_measurement.py` still uses the old one-job-per-state runner (works, but not the new
  classes). Record: `docs/log/2026-10-23_agp-population-layers.md`.
- **jonginn's AGP code moved:** `FockPopulationProgram`, `validate_occupations` and
  `with_storage_waits` are now in `experiments/qsim/fock_population.py` (the
  `floquet_dark_mode_readout.py` shim is deleted). `jonginn/qsim_experiments.ipynb` is kept
  for jonginn, but its first cell still imports the deleted shim; jonginn to update or retire it.
- **One data set catalog**: `analysis_notebooks/datasets/mbr_datasets.yaml` holds every MBR spectroscopy
  data set (job IDs, kind, folder, rough g/K labels, converted manifests); jonginn's human vault
  with plots stays. **All 25 are converted** (2026-10-06). The five old "D72" sets were mixed
  diagonal and off-diagonal, not off-diagonal; they are now `sepNN_pairs_*`. The library loads
  only converted or new job files, and the timing only from their `derived_params`
  (issue 5). Records: `docs/log/2026-10-02_dataset-catalog-and-conversion-round.md`,
  `docs/log/2026-10-06_issue5-d72-and-loaders.md`.
- **Known test failures (46, 2026-11-10):**
  - 43 on the required names (the 11-03 item): 40 in the MBR files (`test_mbr_*`), whose
    fixtures use `tools/migrate_mbr_jobs.py`, and 3 in `test_convert_fock_population_catalog`.
  - `test_matrix_pencil_regression` (3), on purpose for now: left as is while `qsim-analysis`
    compares fitting methods.
  - On pippin, the MBR tests read real jobs under `C:\experiments` (see the NAS item above).
- **Jonginn notebook migration:** the newer work is absorbed or explicitly retired using
  his issue 7 decisions. The five old notebooks and all `KEPT_UNMIGRATED` exceptions are
  gone; the stage-dispatch sweep passes. Acquisition defaults are full basis + RMS with
  interleaved single-shot calibration. On `main` since 2026-10-15. Record: `docs/log/2026-10-05_jonginn-notebook-migration.md`.
- **Test suite cleanup** (2026-10-05, on `main` since 2026-10-15): the one-off migration guards
  are retired (`docs/log/2026-10-05_tests-cleanup.md`). The code still left in jonginn's
  `data_recollecting.ipynb` and `qsim_experiments_highkerr_untracked.ipynb` is tracked in
  `docs/qsim/evidence/2026-09-30_jonginn_notebook_leftovers.md`, no longer by a failing test.
- **Hardware:** the code runs on the device, but the data is not meaningful yet; the
  calibration steps need a manual check.
- **Physics audit** (details in `docs/status/qsim_numerics.md`): the numerical baselines are
  pinned and must pass. They pin the current numbers, not checked physics.

## Docs: which are current

| Doc | Status |
|---|---|
| `docs/STATUS.md` | this file: current |
| `docs/status/measurement.md`, `docs/status/qsim_numerics.md` | per-theme status, current; each lists its own design docs |
| `docs/log/` | dated session records; never edited after their day |
| `docs/archive/` | history |
