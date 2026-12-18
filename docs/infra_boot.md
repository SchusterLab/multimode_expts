# Boot of the measurement infrastructure on pippin

Status: current (2026-12-09). Replaces `start_all.bat`, `job_server/start_server.sh`,
`job_server/start_worker.sh` and the board notebook launch by hand.

## The pieces, in order

| # | Piece | Where | Check |
|---|---|---|---|
| 1 | Pyro nameserver | pippin, 0.0.0.0:9090 (`uv run mm-nameserver`) | `Pyro4.locateNS("192.168.137.26", 9090)` |
| 2 | QICK daemon `Qick101` | RFSoC board, systemd `qick-daemon` (`tools/board/README.md`) | `Qick101` on the nameserver and its port open |
| 3 | Job server | pippin, 127.0.0.1:8000 (`uv run mm-server`) | `GET /health` |
| 4 | Job worker | pippin (`uv run mm-worker`), main checkout only | live PID in `C:\experiments\job_server\worker.lock` |

The runtime files are outside the checkout, in `C:\experiments` (`job_server/runtime_paths.py`):
`config_versions\` (the config archive), `job_server\jobs.db` and `job_server\worker.lock`. A
laptop uses the in-repo paths; a variable in `.env` overrides either default
(`MULTIMODE_CONFIG_ARCHIVE`, `MULTIMODE_JOBS_DB`, `MULTIMODE_WORKER_LOCK`).

Each piece needs the one before it. The board daemon retries until the nameserver is up; the
worker needs the job server's database and `Qick101` at its start (the station reads the soc
config).

## Commands

```
uv run mm-infra status          # one line per piece; exit 0 only if all are up
uv run mm-infra up              # start what is down, in order, wait for each
uv run mm-infra restart worker  # or server, nameserver, board; refuses while a job runs (--force)
uv run mm-infra stop worker
uv run mm-infra board fw v2     # start of a v2 slot (see below)
uv run mm-infra board fw v1     # end of the slot
uv run mm-infra board log
```

`up` starts the pieces on pippin in detached psmux sessions `mm-nameserver`, `mm-server` and
`mm-worker` (`psmux attach -t mm-worker` to see the worker output; detach with the psmux prefix
key, then `d`). It leaves a piece alone that is already up, whoever started it. Run it from
`C:\python\multimode_expts` (main): it refuses in a worktree.

## Firmware v2 slot (Brad, mornings)

```
uv run mm-infra board fw v2     # stops the worker, v2 on the board, C:\python\qick at the v2 commit
uv run mm-infra board fw v1     # v1 on the board, C:\python\qick at the v1 commit, then `up`
```

Both refuse while a job runs. All checkouts import the qick in `C:\python\qick` (`../qick` in
`pyproject.toml`), so the command checks out the matching commit there: v1 = `645f8905`
(0.2.291), v2 = `fc183845` (0.2.418). The worker stays stopped on v2: it follows a board restart,
so it would run our v1 programs on the v2 firmware. `up` (also the boot autostart) and
`restart worker` enforce this: they start the worker only if the board has `FW=v1` and
`C:\python\qick` is at v1. Any other firmware (v2, labdev's v2l) or an unreadable board: the
other pieces start, the worker does not, and `up` prints why. A kernel that imported qick during the slot
has the v2 qick: restart it after `fw v1`. `infra status` shows both sides (`FW=v2, PC qick v2`).
Do not use the launch cell of the board notebook any more.

`uv.lock` records the qick version. So during the slot the first `uv run` writes 0.2.418 into it,
and `git status` shows it as changed; after `fw v1` it has 0.2.291 again. Do not commit it during
the slot. If git still shows it as changed after `fw v1`, but `git diff uv.lock` is empty, only
the line endings differ (uv writes LF): `git checkout -- uv.lock`. If `uv run` itself fails during
the slot, `uv run --no-sync mm-infra board fw v1` skips the lock step.

## Autostart at boot

The Task Scheduler task "Multimode infra autostart" runs at Windows startup (1 min delay), as slab
without a logon (S4U), `uv run python -m job_server.infra up --retries 5 --retry-wait 120` in
the main checkout. Log: `C:\python\infra_logs\autostart.log`. Pippin has no auto-logon, so a
logon trigger would not fire after a crash or an update restart. The task is made by
`tools/register_infra_autostart.ps1` (run once, elevated; S4U needs admin to register). A worker
that the task started runs with other rights: `stop` then uses Ctrl+C in its psmux session. The
per-person Lab servers are not part of it.

## Firewall

The board connects to the nameserver on pippin (TCP 9090). Windows Firewall allows that with a
port rule, "Pyro nameserver 9090 (RFSoC board)" (inbound TCP 9090 from 192.168.137.0/24). Until
2026-12-09 it was a rule for the pixi `python.exe`; with uv the interpreter is in
`AppData\Roaming\uv\python\`, and the board could not connect. If `infra status` shows the
board DOWN with the service active, test from the board:
`ssh rfsoc "timeout 5 bash -c 'echo > /dev/tcp/192.168.137.26/9090' && echo ok"`.

## Failures and what happens

- **Board daemon restarts** (crash, firmware change, board reboot): it registers on a new port.
  The worker renews its proxy before the next job (`MultimodeStation.refresh_soc_proxy`). A job
  that runs while the daemon stops fails; the next job runs normally.
- **`infra stop` gets "access denied":** the process runs with more rights (started from an
  elevated or SSH shell). The command then sends Ctrl+C into its psmux session.
- **Nameserver restarts:** the board daemon registers again within 30 s (its nameserver calls
  have a 10 s time limit since 2026-12-09; before, a call to a stopped nameserver could hang the
  watcher). The worker looks up the
  nameserver before each job.
- **`Qick101` is not on the nameserver:** each job fails at once with "the board daemon is not
  running". `uv run mm-infra status`, then `uv run mm-infra up`.
- A kernel or script with its own real station (not the worker) keeps its old proxy after a board
  restart: call `station.refresh_soc_proxy()`, or make the station again.

## Not in this boot

The per-user Jupyter servers (`~/bin/nb.ps1`, `job_server/lab.py`), Tailscale serve, and the
closed-loop service and watcher (`job_server/closed_loop/start_*.bat`) are started by their users
as before.
