# Infra boot: QICK daemon as a board service, `pixi run infra`, worker follows board restarts

guan and Claude. First item of the infra clean-up (guan has the machine alone).

## Why

- The boot was in `start_all.bat` (from the RDP era) and in the heads of the users. The QICK
  daemon on the RFSoC board was started by hand: log in to the board Jupyter
  (192.168.137.101:9090), run the cells of `QickInstrumentServer_SLAC_Bf5.ipynb`.
- On 12-09 the board daemon was started again at about 12:26 (by a person; board clock is UTC).
  It registered `Qick101` on a new port and with a new object id. The worker keeps the proxy that
  it made at its start (`MultimodeStation._initialize_hardware_real`), so every job after that
  failed with "connection refused" (`JOB-20261209-00152..00172`, a jitter monitor; no data).

## What was done

- **Board:** `tools/board/` holds the daemon (`qick_daemon.py`, `run.sh`, `set_fw.sh`), the
  systemd unit `qick-daemon.service`, a sudoers file and `install.sh`. Installed on the board
  (backups of replaced files are dated), enabled at boot, started with `FW=v1`. The daemon
  needs root and the `/etc/profile.d` environment, the same as PYNQ's Jupyter; that is the
  whole reason the notebook was needed. A thread registers `Qick101` again when the nameserver
  lost it (tested: back after 4 s). Details: `tools/board/README.md`.
- **Board access:** key `~/.ssh/id_ed25519_rfsoc`, host `rfsoc` in `~/.ssh/config` (pippin's
  slab user), host key checked against the board's own key file. Sudo without a password only
  for start/stop/restart of `qick-daemon` and `set_fw.sh v1|v2`.
- **Board notebook:** backup `QickInstrumentServer_SLAC_Bf5.ipynb.bak-20261209-before-service`;
  a note at the top, and its launch cell stops if the service is active (two daemons would load
  the FPGA).
- **Worker:** `MultimodeStation.refresh_soc_proxy()` looks up `Qick101` on the nameserver and
  makes the proxy and `soccfg` again when the URI changed; the worker calls it before each job.
  If `Qick101` is not registered, the job fails at once with a clear message. Test:
  `tests/test_refresh_soc_proxy.py`.
- **`tools/infra.py`** (`pixi run infra status|up|stop|restart|board fw|board log`): the order is
  nameserver, board, job server, worker (guan). `up` starts what is down in psmux sessions
  `mm-nameserver`, `mm-server`, `mm-worker`, and waits for each. Doc: `docs/infra_boot.md`.
  `stop server` stops only Python processes on port 8000: tailscaled also listens there.
- `.gitattributes`: `tools/board/**` always LF (the checkout has `core.autocrlf=true`).
- `README.md` and `AGENTS.md` point to `pixi run infra`.

## Decisions (guan)

- Boot scope: nameserver, board daemon, job server, worker. The per-user Jupyter servers,
  Tailscale serve and the closed-loop service stay as they are (labdev replaces them later).
- Work on `main` directly.
- `start_all.bat` and `job_server/start_*.sh` are deleted (guan ran `infra up` on 12-09).

## Open

- Done later the same day: `infra stop` (with a Ctrl+C fallback when Windows refuses), and
  the autostart task (see the end of this file).
- The board root disk is 88 % full (1.7 GB free).

## Later: one command for the v2 slot

- Brad uses v2 each morning. By hand that was: the board notebook cell with `FW=v2`, and a
  checkout of `fc183845` in `C:\python\qick` (back to `645f8905` after the slot). The qick reflog
  shows this every day at about 06:15 and 09:45; on 12-09 the way back was at 12:23, and the
  board restart at about 12:26 is the one that broke the jitter jobs.
- `pixi run infra board fw v2|v1` now does both sides. On v2 it also stops the worker: the worker
  now follows a board restart, so a queued job would run v1 programs on v2. `fw v1` ends with
  `up`. No guard in code for the tProc type: two users, decided by guan.
- `infra stop` falls back to Ctrl+C in the psmux session when Windows refuses access.
- Tested: v2 round trip with an empty queue (board and PC both 0.2.418, tProc
  `qick_processor`), then v1 (worker up again, tProc v1).

## Later: autostart at boot (after the uv migration)

- Task "Multimode infra autostart": at startup, S4U as slab, `infra up --retries 5` (new option:
  try again after 120 s when a piece does not come up, for example the board still booting).
  Registered by guan with `tools/register_infra_autostart.ps1` (elevated). Tested by hand: worker
  stopped, task run, worker up in real mode, still running after the task ended (Task Scheduler
  does not stop the psmux children); `infra stop worker` from a normal shell works through the
  Ctrl+C fallback. Not tested: a real reboot, where no psmux server runs before the task.

## Later: Ctrl+C in the psmux panes

- Ctrl+C (typed in an attached pane, or `send-keys C-c`) did not reach the pieces. Cause: the
  Windows "ignore Ctrl-C" process flag, which children inherit. A process started from SSH, rex
  or the Task Scheduler has it set; psmux and every pane got it from `infra`. Not a psmux bug
  (psmux issue #812 is the same report), so a move to zellij would not fix it alone.
- Fix: `start_local` in `job_server/infra.py` calls `SetConsoleCtrlHandler(None, False)` before
  it starts psmux. Tested: a test pane gets `KeyboardInterrupt` from `send-keys C-c`; after a
  restart of nameserver, server and worker, all their python processes have the flag clear.
- Not changed: `~/bin/nb.ps1` (Lab sessions). Jupyter interrupts kernels by another path.

## 2026-12-10: `fw v1` failed after Brad's v2 slot

- After `fw v2`, `uv run mm-infra board fw v1` failed before `mm-infra` started: `uv run` read
  the v2 qick metadata again and tried to build pynq 3.0.1 from source (`os.uname` missing on
  Windows). Cause: `environments` named `win32` without the CPU, so uv also solved for Windows on
  ARM, where qick needs pynq, and the v2 qick caps pynq <3.1. The pixi round trip above did not
  re-solve; the uv migration came after it and the round trip was not tested again.
- Restored by hand with `uv run --no-sync python -m job_server.infra board fw v1`.
- Fix: `environments` names the CPU (`win32` + `AMD64`, `darwin` + `arm64`). The lock loses pynq,
  pynqutils, pynqmetadata, grpcio, grpcio-tools, protobuf, python-magic and nest-asyncio, and with
  pynqutils gone setuptools goes from 80.0.0 to 84.2.1 (Dependabot #7, #8).
- Tested: full pytest gives 30 failed, 5 errors; the same tests fail on the old lock (golden ASM,
  fock catalog, matrix pencil, MBR data on the NAS). Round trip with an empty queue: `fw v2`, a
  plain `uv run` builds qick 0.2.418 and changes `uv.lock`; `fw v1` gives qick 0.2.291, all four
  pieces up. After it, `uv.lock` differed from HEAD only in line endings (`docs/infra_boot.md`).
