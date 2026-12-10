# Runtime files out of the checkout: config archive, job DB and worker lock in `C:\experiments`

guan and Claude. Second item of the infra clean-up, branch `runtime-paths`.

## Why

- The live config archive (`configs\versions\`, 208 MB) and the job DB (`job_server\jobs.db`,
  3 GB) were gitignored files inside the main checkout. Each extra worktree on pippin needed a
  junction or a symlink to them. On 2026-10-06 `git worktree remove --force` deleted the archive
  through such a link (`docs/log/2026-10-07_config-archive-deletion.md`).
- The backup had a separate step for the archive, and a list of in-repo files to include.
- Both were in the repo only so that mock runs work on a laptop. A laptop can keep in-repo
  paths; pippin does not need them.

## What was done

- **`job_server/runtime_paths.py`** (new) is the one place for the paths. `config_archive()`,
  `jobs_db()`, `worker_lock()`: an environment variable (`MULTIMODE_CONFIG_ARCHIVE`,
  `MULTIMODE_JOBS_DB`, `MULTIMODE_WORKER_LOCK`, also from `.env`) wins; else on pippin
  `C:\experiments\config_versions`, `C:\experiments\job_server\jobs.db`,
  `C:\experiments\job_server\worker.lock`; else the old in-repo paths. `is_production_pc()`
  moved here from `experiments/station.py`.
- **`experiments/local_env.py` moved to `job_server/local_env.py`**: `runtime_paths` needs it, and
  `job_server` must not import from `experiments`.
- **Guards on pippin:** `ConfigVersionManager` and `get_database` raise `FileNotFoundError` when
  the default archive or DB is missing, instead of making a new, empty one.
- **Reused versions:** when `ConfigVersionManager` finds an equal earlier version, it now gives the
  local path of the file (`resolve_local_path`), not the absolute path stored in the DB row. So
  the rows with the old `C:\python\...\configs\versions\` paths keep working after the move;
  the rows are not rewritten.
- **Callers** use the resolver: `config_versioning`, `database`, `worker` (lock), `floquet_timing`,
  `run_mode`, `run_qsim_suite`, `gen_device_parameters`, `setup_new_db`, `tools/infra.py`, and
  five of guan's notebooks (which had the archive path written in).
- **Backup (`tools/backup_to_nas.py`):** the separate archive step is gone; `config_versions\`
  goes with the copy of `C:\experiments`. That copy leaves out `jobs.db`, its WAL and the lock;
  the DB still goes through the online snapshot. The first run after the move copies the archive
  again (208 MB) to its new place on the NAS; the old NAS copy stays.
- **Docs:** AGENTS.md (the worktree link section is replaced; the link rule stays for old
  worktrees), `docs/data_backup.md`, `docs/infra_boot.md`, `job_server/README.md`, STATUS.md.
- **Tests:** `tests/test_runtime_paths.py` (defaults on and off pippin, the variable wins, the
  guards, the reused-version path). Full suite: no new failures against main.

## The cut-over

`tools/move_runtime_state.py` (one-off; `--dry-run` first). It needs the worker, the job server
and every kernel with a station stopped. It checks that, renames the archive and the DB files to
`C:\experiments` (same volume, no copy), leaves marker text files at the old paths (old code
then fails at once instead of starting an empty copy), and removes the old worktree links (the
links only). Then `pixi run infra up`.

- psutil `open_files()` did not see the server's and worker's handles on `jobs.db`. The script
  tests with a trial rename instead: Windows refuses to rename a file that is open. Tested: it
  gave all three DB files as busy while the server and worker ran.

## The cut-over, 2026-12-09 at about 17:48

- Done. `C:\experiments\config_versions\` (25298 files) and `C:\experiments\job_server\jobs.db`
  (2.8 GiB, with its WAL). Markers at the old paths. The links in `_guan`, `_theory` and `_uv`
  are removed. `pixi run infra up`: all four up; the server gives the old jobs, and the latest
  version (CFG-M1-20261208-00112, stored with its old path) resolves to the new archive.
- `pixi run infra stop worker` failed with "access denied": the worker and server ran in
  session 0 with more rights than the agent's shell. Ctrl+C into the psmux sessions
  `mm-worker` and `mm-server` stopped them cleanly.
- The trial rename found the DB still open after that. The Windows Restart Manager
  (`RmGetList`) gives the processes that hold a file: seven idle kernels of jonginn's Lab server
  (port 2405, from 12-08) and the agent's own kernel. jonginn was away; with guan's yes the seven
  kernel processes were stopped by PID. Their state is lost; their notebooks need a new run.
- `_guan` (v2) and `_theory` do not have `runtime_paths` yet. Their old code looks for the archive
  and the DB in their own checkout, now without links. Merge main into them before they read the
  config archive or the job DB on pippin. `uv-migration` was moved forward to main.
