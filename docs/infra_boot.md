# Boot of the measurement infrastructure on pippin

Status: current (2026-12-09). Replaces `start_all.bat`, `job_server/start_server.sh`,
`job_server/start_worker.sh` and the board notebook launch by hand.

## The pieces, in order

| # | Piece | Where | Check |
|---|---|---|---|
| 1 | Pyro nameserver | pippin, 0.0.0.0:9090 (`pixi run nameserver`) | `Pyro4.locateNS("192.168.137.26", 9090)` |
| 2 | QICK daemon `Qick101` | RFSoC board, systemd `qick-daemon` (`tools/board/README.md`) | `Qick101` on the nameserver and its port open |
| 3 | Job server | pippin, 127.0.0.1:8000 (`pixi run server`) | `GET /health` |
| 4 | Job worker | pippin (`pixi run worker`), main checkout only | live PID in `C:\experiments\job_server\worker.lock` |

The runtime files are outside the checkout, in `C:\experiments` (`job_server/runtime_paths.py`):
`config_versions\` (the config archive), `job_server\jobs.db` and `job_server\worker.lock`. A
laptop uses the in-repo paths; a variable in `.env` overrides either default
(`MULTIMODE_CONFIG_ARCHIVE`, `MULTIMODE_JOBS_DB`, `MULTIMODE_WORKER_LOCK`).

Each piece needs the one before it. The board daemon retries until the nameserver is up; the
worker needs the job server's database and `Qick101` at its start (the station reads the soc
config).

## Commands

```
pixi run infra status          # one line per piece; exit 0 only if all are up
pixi run infra up              # start what is down, in order, wait for each
pixi run infra restart worker  # or server, nameserver, board; refuses while a job runs (--force)
pixi run infra stop worker
pixi run infra board fw v1|v2
pixi run infra board log
```

`up` starts the pieces on pippin in detached psmux sessions `mm-nameserver`, `mm-server` and
`mm-worker` (`psmux attach -t mm-worker` to see the worker output; detach with the psmux prefix
key, then `d`). It leaves a piece alone that is already up, whoever started it. Run it from
`C:\python\multimode_expts` (main): it refuses in a worktree.

## Failures and what happens

- **Board daemon restarts** (crash, firmware change, board reboot): it registers on a new port.
  The worker renews its proxy before the next job (`MultimodeStation.refresh_soc_proxy`). A job
  that runs while the daemon stops fails; the next job runs normally.
- **Nameserver restarts:** the board daemon registers again within 30 s. The worker looks up the
  nameserver before each job.
- **`Qick101` is not on the nameserver:** each job fails at once with "the board daemon is not
  running". `pixi run infra status`, then `pixi run infra up`.
- A kernel or script with its own real station (not the worker) keeps its old proxy after a board
  restart: call `station.refresh_soc_proxy()`, or make the station again.

## Not in this boot

The per-user Jupyter servers (`~/bin/nb.ps1`, `launch_lab.py`), Tailscale serve, and the
closed-loop service and watcher (`job_server/closed_loop/start_*.bat`) are started by their users
as before.
