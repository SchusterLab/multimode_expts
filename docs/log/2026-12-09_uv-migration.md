# pixi to uv

guan and Claude. Third item of the infra clean-up, branch `uv-migration`. Why: labdev needs a
plain venv (no conda env).

## What was done

- **Environment:** `pyproject.toml` has `[project.dependencies]` (the conda names changed to
  PyPI names), a `dev` group (pytest, ruff, basedpyright), `[tool.uv.sources]` qick =
  `../qick` (editable), and `[tool.uv] environments` for win32 and macOS arm64. `uv.lock`
  replaces `pixi.lock`; 232 packages. Python: the uv-managed CPython 3.12.16 (`.python-version`).
  - Added as direct dependencies, because the code imports them and under pixi they came only
    with other packages: scipy, requests, psutil, PyYAML (conda `yaml` is libyaml),
    python-dateutil, cycler, ipython, threadpoolctl, jupyter-client, jupyter-core, nbclient,
    nbconvert, nbformat.
  - Dropped: visdom (an sdist that needs `pkg_resources`; only an optional import in
    `measurement_notebooks/figure_autoshow.py`), pip.
- **Commands:** the pixi tasks are console scripts (`[project.scripts]`, guan's choice):
  `uv run mm-infra`, `mm-lab`, `mm-server`, `mm-worker`, `mm-nameserver`, `mm-monitor`. For
  that, `tools/infra.py`, `launch_lab.py` and `start_nameserver.py` moved to `job_server/`
  (`infra.py`, `lab.py`, `nameserver.py`). `pole-report` is now `uv run python tools/pole_report.py`.
  `mm-server` keeps the task's 127.0.0.1:8000; `mm-worker` sets line buffering (was `python -u`).
- **Kernels:** the kernelspecs `multimode-direct` and `multimode-local` and their launchers
  `kernel_launcher.py` / `kernel_launcher_local.py` are deleted. They set the DLL search path of
  the conda env; in VS Code, select `.venv\Scripts\python.exe` as the kernel instead (once per
  person). Lost with them: the patch of `kernel_launcher.py` (2026-05-24) that made interrupt in
  VS Code stop a running cell on Windows. If interrupt does not work any more, bring it back
  from git. The per-person kernelspec of `nb.ps1` (shared Lab server) is now `uv-cwd`
  (`uv run python -m ipykernel_launcher`: the venv of the kernel's folder, so a worktree kernel
  runs the worktree's code); `tools/kernel_exec.py` asks for it.
- **Text:** "pixi run ..." changed to the uv commands in 110 files (docs, docstrings, notebook
  headers). Not in `docs/log` and `docs/archive`: they are history.
- **`PYTHONUTF8=1`:** pixi set it at activation; uv cannot. On pippin it is a Windows user
  variable. macOS uses UTF-8 already. `PYTHONNOUSERSITE` is not needed: a venv has no user site.
- **pixi stays for global tools** on pippin (`pixi global`: rclone, jupytext, nvim-python).

## Tests

Full suite without `slow`, against main under pixi: same failures except 4 new ones, all of
`test_agp_experiment.py::test_correlations_and_errors_from_the_moments`. Cause: in that case the
model has all its weight in DC; the other weights are 0 in exact math. Conda numpy (MKL) gives
8e-35 for one of them, PyPI numpy (OpenBLAS) gives 0.0, and `agp_display.py` then takes `.max()`
of an empty selection. A bug that the round-off hid; fixed (a line with no weight above 0 is
skipped). One test passes now that failed under pixi
(`test_matrix_pencil_regression.py::test_matches_saved_outputs[quickplot-disorder]`).

The first run in a new venv is slow (about 3 times): the first imports write all the `.pyc`
files. Later runs: 5:18, the same as pixi.

## The cut-over, 2026-12-09 evening

- Main moved to the branch (fast-forward), `uv sync` in main. `PYTHONUTF8=1` as a user variable.
  The backup task runs `uv.exe run python tools\backup_to_nas.py` (with `set PYTHONUTF8=1`).
  Kernelspecs `multimode-direct` and `multimode-local` deleted. `~/bin/nb.ps1` on uv (`uv-cwd`
  spec, ports from `job_server/lab.py`, `-NoAttach`; backup `nb.ps1.bak-20261209-pixi`). Lab
  8765 and 2405 restarted on uv; tested: a `uv-cwd` kernel in main and one in a worktree each run
  their own `.venv`, UTF-8 mode on.
- **Firewall:** after the nameserver restart on uv the board could not connect. The inbound Allow
  rules were for the pixi `python.exe` only; uv's interpreter has none. Fix (admin): a port rule
  for TCP 9090 from the board network (`docs/infra_boot.md`).
- **Two bugs found on the way:** (1) the board watcher called the nameserver with no time limit,
  and hung on the stopped nameserver: it now uses a proxy with a 10 s limit (installed on the
  board, backup `qick_daemon.py.bak-20261209-nstimeout`). (2) `mm-infra stop` with the Ctrl+C
  fallback then called `wait()` on a process it may not open: it now polls instead.
- psmux panes take the environment of the psmux server, not of the user: `mm-infra` and
  `nb.ps1` set `PYTHONUTF8` in each command they start.
- Still on pixi: four VS Code kernels in the RDP session (since 12-07). `.pixi` stays until they
  are closed; `_guan` (v2) stays on pixi until the v2 decision.

## Later the same evening: Dependabot, and a lesson about `uv sync` on Windows

- Dependabot (now that GitHub can read `uv.lock`): jupyterlab-git 0.51.4 -> 0.54.1 (two high:
  stored XSS to code execution, excluded-path bypass); litellm 1.97 -> 1.113.1 by a constraint
  (high, but only in the LiteLLM proxy, which we do not run; it brings boto3, and python-dateutil
  goes 4.0 -> 2.9 because botocore needs <3). setuptools stays 80.0.0: pynqutils 0.1.3 (qick)
  needs `<=80`; its two alerts (low, medium) are for source builds. Tests: no new failures.
- Found on the way: the uv lock had `mcp` 2.3, and notebook-intelligence 4.8 needs mcp 1.x
  (pixi had 1.27), so the Lab AI extension did not load since the cut-over. Now `mcp<2`.
- **`uv sync` cannot install the project again while a console script runs:** Windows locks a
  running `.exe`, and a change to `pyproject.toml` makes uv replace `Scripts\mm-*.exe`. The
  first sync stopped half way (mm-infra.exe removed, mcp half installed); `uv sync
  --no-install-project --inexact` repaired the packages. Now the long-running pieces start as
  `uv run python -m job_server.<module>` (`mm-infra`), jonginn's Lab as `uv run python -m
  job_server.lab jonginn`, and `nb.ps1` as `uv run python -m jupyter lab`. The `mm-*` commands
  stay for short commands typed by people.

## uv on pippin

uv 0.13.13 in `C:\Users\slab\.local\bin` (on PATH). winget downloaded and checked the zip but
could not unpack it in a non-interactive session; the zip (hash as in the winget manifest) was
unpacked by hand. Because of that, neither winget nor `uv self update` knows this copy: to
update, replace the three files (`uv.exe`, `uvx.exe`, `uvw.exe`).
