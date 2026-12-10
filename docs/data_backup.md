# Data backup on pippin

Last checked: 2026-12-09 (runtime state moved into `C:\experiments`). This file tells what on pippin has a backup, where it goes, how to
check a run and how to restore. The script is `tools/backup_to_nas.py` (its docstring has the
technical details).

## What goes where, every night at 00:00

| On pippin | On the NAS (`slabnas`, `/volume1/slab/Multimode/`) | Rule |
|---|---|---|
| `C:\experiments` (HDF5 data, logs, pickles, and the config-version archive `config_versions\`) | `BF5_expts_autosync` | Only new or changed files. Files written in the last hour wait for the next night. The live job DB files in `job_server\` are left out (next row). |
| `C:\experiments\job_server\jobs.db` | `BF5_jobs_db_pippin/jobs.db` | A consistent snapshot (SQLite online backup). It replaces last night's copy. |
| Retired `jobs*.db*` files in `C:\python` | `BF5_jobs_db_pippin/` | Copied once and never overwritten. |

Until 2026-12-09 the config archive was in the checkout (`configs\versions`) and went to
`BF5_config_versions`. That NAS folder is kept as it is; new versions go to
`BF5_expts_autosync/config_versions`.

- **Copy only.** A file deleted on pippin stays on the NAS. So you can empty old folders of
  `C:\experiments` by hand when the disk is full (this was done on 2026-11-09). After that, the
  NAS has the only copy of those folders. **Never remove `config_versions\` or `job_server\`:**
  they are the live config archive and the live job DB (`job_server/runtime_paths.py`).
- **How it runs:** the Windows Task Scheduler task `Multimode NAS backup` runs
  `tools/backup_to_nas.py`, which runs rclone over sftp (`ssh slabnas`, through Tailscale). The
  task runs only when slab is logged on; a disconnected RDP session is enough. If slab is not
  logged on at 00:00, the run starts at the next logon. One run at a time.
- **How long:** a normal night takes about 25 minutes, most of it for the jobs.db snapshot
  (2.7 GB in 2026-12). The speed is about 2.5 MiB/s (about 9 GB per hour), so a large catch-up
  takes hours.
- **Do not run a long backup as a background task of an agent session.** Claude Code stops its
  background tasks when free memory is low (less than 1 GB). Use the Task Scheduler:
  `Start-ScheduledTask -TaskName 'Multimode NAS backup'`.

## How to check a run

- Read the last line of `C:\experiments\backup_daily.log` (the same line is also in
  `C:\python\backup_logs\daily.log`). A good run shows `exit=0 errors=0`. The line also gives the
  number of new files, the bytes copied and the newest data file.
- Do not trust the result in the Task Scheduler: it shows 0 even when a run fails.
- The full log of each run is in `C:\python\backup_logs\` (kept 90 days). If the script fails
  before it writes its log, the error is in `C:\python\backup_logs\task_output.log`.
- `pixi run python tools/backup_to_nas.py --dry-run` lists what the next run would copy.

## How to restore

On pippin, with the rclone remote `slabnas` (in slab's `rclone.conf`):

```
rclone copy slabnas:/slab/Multimode/BF5_expts_autosync/<folder> C:\experiments\<folder>
```

Over sftp the NAS path starts at the shared folder (`/slab/...`); over ssh it is
`/volume1/slab/...`. Older versions of a file are in the NAS snapshots (next section), for
example `/volume1/slab/#snapshot/<time>/Multimode/BF5_jobs_db_pippin/jobs.db` over ssh.

## The NAS itself

- RAID6 with 7 disks (26 of 53 TB used on 2026-12-02).
- **Snapshots:** the `slab` share has snapshots (68 on 2026-12-02, from 2026-03-31 to the last
  hour). They keep older versions, for example older jobs.db copies. They are on the same
  disks, so they do not protect against a failure of the NAS.
- **Hyper Backup:** DSM has two tasks to USB disks; the second one backs up all of `/slab`. On
  2026-12-02 no USB disk was connected, and the Hyper Backup log needs DSM admin access, so
  it is not known if the NAS has a working second copy. Check this in DSM > Hyper Backup.
- The NAS has 4 GB of RAM. Keep the rclone load low (2 transfers, 4 checkers): on 2026-12-01 a
  run with 8 transfers and 16 checkers stopped the NAS services, and the NAS had to be
  restarted.

## What has no backup

- **Code that is not on GitHub:** commits that are not pushed and files that are not
  committed. Code is backed up only by `git push`.
- Files in user profiles: SSH keys, `rclone.conf`, agent memory files.
- The Obsidian vault (`G:\Shared drives\SLab\Multimode\Lab\`) is on a Google shared drive, so
  Google keeps it, not this backup.

## Old setup

Until 2026-11-09 the NAS pulled the data from pippin (`~/bin/pippin_backup.sh` on slabnas, run by
the DSM scheduler) through the SLAC jump host. The jump host no longer accepts its key. That job
stays off (`~/bin/pippin_backup.disabled`). Do not turn it on again while the push from pippin
runs: both write to the same NAS folders.
