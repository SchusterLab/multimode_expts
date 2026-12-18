# AGENTS.md

Shared instructions for coding agents (Codex, Claude Code, Cursor, …) working in
this repo. Human contributors: see `README.md` for install/run, and `docs/` for
long-form design specs. This file is for the things we otherwise re-explain at
the start of every session.

## The labdev line (tProc v2) — read this before the rest

Branch `labdev` moves bf5 device work to labdev (tProc v2). guan and jonginn own this repo; Dave's
agents did the first port. Where this section and the rest of this file disagree, this section
wins. The rest describes the v1 path (job server, worker on `main`, `MultimodeStation`,
`mm-infra`, Obsidian vault): it still exists on `main`, but it does not apply to work on `labdev`.
Work on the labdev line goes on branches `labdev-<owner>/<step>` cut from `labdev`, merged by PR.

- **State:** `docs/status/autocal.md` (labdev autocal, current). Design and port notes:
  `docs/labdev/`. Ignore `docs/STATUS.md` and
  `docs/running_experiments.md` for device work here (v1).
- **Device jobs:** through labdev only: `labdev submit bf5 mmlab.autocal:autocal --config <branch> ...`
  (or `mmlab.jobs:run`). The engine runs the **pushed** commit of the submitting checkout:
  commit and push before every submit. One job at a time (one FIFO queue per setup, shared with others).
  Never load firmware. Never message Dave without guan's OK.
- **Config:** one labdev config branch per coupler bias (`flux-0.15mA`, `flux-0.40mA`, ...).
  No branch is canonical. Do not write config `main` without the owner's OK (Dave's agent used it). Pass the matching
  `coupler_A` on every job.
- **Records:** the labdev notebook `bf5`, not the vault and not `docs/log` (skill
  `labdev-notebook` in `qubit-measurement/skills/`). Keep measured numbers and model numbers
  apart, name runs by their code, write corrections as new entries. `docs/log/` and the status
  file hold only code facts and the job plan.
- **Python for labdev:** `C:\Users\cnhaj\.venvs\labdev-mm` (qick 0.2.450, labdev deps), with
  `PYTHONPATH=<this checkout>;<qubit-measurement>`, run as `python -P -W ignore -m labdev.cli ...`.
  The repo's uv env (qick v1) is for the v1 code and its tests.

## Start here: current state and paper trail (v1 path)

- **Read `docs/STATUS.md` first.** It lists the themes and the cross-theme items.
  For branches and worktrees, use `git worktree list` and `git branch -vv`. Then read the status file of your theme under `docs/status/`: where
  things stand, what is next, which docs are current. Read `docs/log/` only when you need the
  history. These files record the code, not the device: the device state and physics results
  are in the Obsidian vault day files.
- What to record where (status files, `docs/log/`, the vault), and when: see "Records" in
  `docs/measurement_session_workflow.md`. Follow it for every session, code-only or not.
- Design specs (`docs/qsim/*.md` etc.) start with a `Status:` line. When one is
  replaced, say so on that line and name the successor. Keep specs to the design; put
  progress and handoff notes in the log.

## Commands (Windows and macOS; times on the Alienware)

| What | Command |
| --- | --- |
| New worktree | `uv run tools/new_worktree.py <owner> <topic>`: `../mm-labdev-<owner>-<topic>` on a new branch `labdev-<owner>/<topic>` from `origin/labdev`, then `uv sync` (20 s with a warm uv cache). It must sit beside `../qick`. |
| Sync | `uv sync` (15 s warm; a cold cache takes minutes: run it in the background) |
| All tests | `uv run pytest -n 8` (80 s; one process: 4 to 5 min). One area: `uv run pytest tests/test_x.py` |
| labdev tests | `uv run tools/test_labdev.py` (70 s): `tests/labdev` in the engine's env (qick 0.2.450 + labdev from `../qubit-measurement`). The repo env skips that folder, since it has qick v1. |
| Type check | `uv run basedpyright <files>` (whole repo 60 s, baseline 11080 errors: check the files you changed) |
| Lint | `uv run ruff check <files>` (whole repo: about 6500 old findings, mostly notebooks: check the files you changed) |
| labdev client | Not in this env. `labdev <cmd>` where the machine has a wrapper, else `PYTHONPATH=<qubit-measurement> <its venv's python> -P -m labdev.cli <cmd>`. `labdev` with no command prints the help; `--help` does not work over HTTP. |

Tests on real data files skip when no data root is mounted (`MULTIMODE_DATA_ROOTS` in `.env`). A red test is a real failure: fix it, or mark it `xfail(strict=True, reason=...)` with the decision it waits for. Agents' shell commands stop after 2 minutes: run longer ones in the background.

## Python setup

- **Always `uv run python`, not bare `python`/`python3`.** The repo has its own uv venv
  (`.venv` in each checkout, from `uv.lock`); a bare interpreter picks up the wrong packages. Same
  for `uv run pytest`, `uv run jupyter`, etc. `uv sync` makes or updates the venv; `uv run`
  does that too when the lock changed. (pixi until 2026-12-09; `pixi` now only runs global
  tools on pippin, such as rclone.)
- Commands are console scripts in `pyproject.toml` under `[project.scripts]`: `uv run mm-infra`,
  `mm-lab`, `mm-server`, `mm-worker`, `mm-nameserver`, `mm-monitor`.
- **Shared kernels:** to run code or notebook cells in a kernel of the always-on Lab server
  (port 8765) by its session name, use `tools/kernel_exec.py` (`list`, `start`, `cells`, `run`,
  `interrupt`; see its docstring and "Kernels" in `docs/measurement_session_workflow.md`). Do not
  write a new client for this.
- Imports: a top-level folder is importable only if it is listed under
  `[tool.setuptools.packages.find] include`. After a change to that list, run `uv sync`
  in each checkout: it rewrites the editable-install finder that maps the packages.


## Repo map

| Path | What lives there |
| --- | --- |
| `experiments/` | Experiment classes. Top level modules are infra. Subpackages are themed by physics. Typically each module contains one QICK Program and its related Experiment class, but not a hard rule. |
| `fitting/` | Estimators: data in, parameters or numbers out (fits, kernel integrals, error propagation), + display. `fitting/qsim/` |
| `theory/` | Models: parameters in, predictions out (Hamiltonians, dynamics, correlators, spectral sums). Imports only numpy/scipy. See `docs/qsim/theory_package.md` |
| `job_server/` | FastAPI job queue, worker, client, config versioning, dashboard. See `job_server/README.md` |
| `slab/` | Vendored legacy `slab` code, kept in its original state. |
| `configs/` | YAML hardware/experiment configs, calibration CSVs, `versions/` snapshots managed by a versioning system |
| `analysis_notebooks/`, `measurement_notebooks/` | Notebooks with per-user sandboxing. Not a library — do not import code from outside. Exception for data: `analysis_notebooks/datasets/` holds the shared data-set registries (YAML), which modules and tests may read. The AGP data sets are notes in the vault instead (`<vault>/Lab/datasets/AGP/`, `docs/dataset_notes.md`) |
| `tests/` | pytest. |
| `docs/` | `STATUS.md` (current state, start here), `log/` (dated session records), design specs, architecture notes, history |
| `tools/` | One-off maintenance scripts |


## Notes

- Outside infra, the core of this repo consists the physics modules under `experiments/`. The canonical design pattern follows the protocol laid out in `slab/experiments`: one physics experiment consists of data acquisition code and the (naturally coupled) analysis and display code. However, much of the existing code breaks this pattern, sometimes with good reasons, often not. Exercise judgment.
- The life cycle of a measurement typically starts from instantiating a `MultimodeStation`. See notebooks (ipynb or jupytext .py) under the measurement_notebooks sandboxes for details and submitting jobs to the job server using one of the runners. The canonical general pattern for measurement submission was first laid out in the single qubit autocalibrate notebooks: define default config, customize pre- and post-job functions if needed, execute with kwarg overrides. Keep this pattern, wrap complex behaviors in proper modules and leave the notebooks as clean as reasonably possible.
- A notebook or script runs with its own folder as the working directory: Jupyter Lab does this, and a REPL bound to a script must too. So use relative paths (`Path("figures")`, `"../datasets/x.yaml"`) and import sibling helpers directly. Do not add `__file__`, repo-root searches or `sys.path` fallbacks for other working directories. Imported helper modules may still use `__file__`.
- Load data from the files directly. Do not add local caches of loaded data. If loading over the network is too slow, fix that on the data side (for example, aggregates without single shots made on pippin).
- Find data files with `experiments.data_paths`: `locate("<experiment>/assembled_data/<file>")` (also `data/`, `derived_data/`, or a path recorded on another machine), `resolve_job_paths(job_ids)` for jobs. The data roots of a machine are `MULTIMODE_DATA_ROOTS` in its `.env` (more than one: old experiment folders are on slabnas, new ones on pippin). Do not write another loader, and do not put a mount path or `C:\experiments` in code or notebooks.
- Theory goes in `theory/`, estimators in `fitting/`, and an Experiment class's `analyze()` and `display()` call both. Do not write a model or an analysis chain inline in a notebook: put it in the module, and let the notebook set parameters and call it (example: `analysis_notebooks/guan/agp/agp_disorder_scan.py`). The old `simulation/` notebooks were deleted on 2026-10-24; git tag `raqm-simulation-notebooks` is the last commit that has them.
- The canonical output is HDF5 files. Experiment object pickles are available for ephemeral debugging only. Do not rely on them for data persistence or read out.
- Nor is the `jobs.db` database a good place for durable physics data or record keeping: those should belong in HDF5 metadata. The full db only lives on one machine. Relying on it makes data exchange (for collaborator analysis or eventual publication) impossible.
- As a default, it's preferable to save aggregated/processed data as new HDF5s with provenance and param persistence rather than overwriting raw data files.
- Exception (2026-12-08, `docs/qsim/dataset_stages.md`): a top-level data set HDF5 that is made by analysis can be written again in place by a rebuild tool; the old file moves to `<experiment>/assembled_data_old_<YYYYMMDD>/`. Job files and per-W files are never rewritten. The top-level file holds every analysis stage with its errors; to see a data set, use `vault_datasets.load(key)` and the stage figures on its vault note (`tools/dataset_notes.py figures <key>`).


## Environment

This repo has the origin on GitHub and checked out on various different machines.
One special machine is the measurement PC (`pippin-meas`) that has real hardware
connections and holds the live runtime files (data, job queue, config versions etc).
We can refer to this as prod or pippin. Pippin is a Windows machine. As of 2026, python code including this repo lives under `C:\python\` on this machine.
Data (HDF5 files, logs, etc) live under `C:\experiments\`.
A nightly task copies the data, the config-version archive and the job DB to the Synology NAS:
see `docs/data_backup.md` for what has a backup, how to check a run and how to restore.
There is further an Obsidian vault under Google Drive (`G:\Shared drives\SLab\Multimode\Lab\`) that stores automatically logged measurement summaries and plots.

On prod, we typically use a job server and worker for multi-user job submission. The worker monopolizes hardware connections and executes jobs in sequence.
To check or start the infrastructure (Pyro nameserver, the QICK daemon on the board, job server, worker), use
`uv run mm-infra status` and `uv run mm-infra up` (`docs/infra_boot.md`). The board is reachable as `ssh rfsoc`.
However, there are mock modes offered in station to use mocked hardware on/off prod to test new or buggy measurement code. One can also choose to bypass the job queue and directly dispatch code execution to connected hardware *if one knows this to be safe*.

Other checkouts might have their own, local env files or memory notes explaining how to access various resources on prod.
Prod is typically accessed via SSH overall and sometimes RDP.
Users can tunnel various prod ports to their own machine for various purposes: Jupyter server, SMB share for data files, FastAPI job server for job queue monitoring, etc. Google drive can also sync the logging vault directly.
Ask the user how to access prod resources if this is needed and not instructions are found.

At any rate, remote job submission is not set up yet so off-prod runs are typically for data analysis, initial prototyping of new measurement code via mock station ASM compilers etc.
Even on prod, job execution is still coupled to the canonical main branch at `C:\python\multimode_expts`. Worker will only pick up code there, not in other checked out worktrees.

### Live runtime state on prod: in `C:\experiments`, not in a checkout

Since 2026-12-09 the config-version archive, the job DB and the worker lock are in
`C:\experiments\config_versions\` and `C:\experiments\job_server\` (`job_server/runtime_paths.py`;
a `MULTIMODE_*` variable overrides each one; off prod the defaults are the gitignored places in the
checkout). Every checkout and worktree uses them directly, so a worktree needs no link, and
`git worktree remove` is a plain git operation again.

- Never delete `C:\experiments\config_versions\` or `C:\experiments\job_server\`. The only
  other copy is the nightly NAS backup (`docs/data_backup.md`). On 2026-10-06 a recursive delete
  through a worktree link emptied the archive (`docs/log/2026-10-07_config-archive-deletion.md`).
- A worktree made before 2026-12-09 may still have the old links (`configs\versions` junction,
  `job_server\jobs.db` symlink). Check `(Get-Item <path>).LinkType` before any recursive delete,
  and remove a link with `cmd /c rmdir <link>` (no `/s`) or `Remove-Item <file link>` first. Git
  Bash `find` does not enter junctions, so "0 files" there does not mean empty.

## Running on the real device (v1 path; on this branch see the labdev section at the top)

We are starting to explore the possibility of agentic execution of real experiments on the device. 
Before you submit any job to the real device, read `docs/running_experiments.md` (how the code
and the device behave) and `docs/measurement_session_workflow.md` (how we work: kernels,
records, the order of a session).

