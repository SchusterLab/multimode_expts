# QICK daemon on the RFSoC board

Status: current (2026-12-09). The QICK Pyro daemon (proxy name `Qick101`) on the BF5 RFSoC board
(192.168.137.101, PYNQ 2.7) runs as the systemd service `qick-daemon`. It replaces the launch cell
of the board notebook `QickInstrumentServer_SLAC_Bf5.ipynb`. The whole boot order (nameserver,
board, job server, worker) is in `docs/infra_boot.md`.

## Files

| Here | On the board | What |
|---|---|---|
| `qick_daemon.py` | `/opt/qick-daemon/qick_daemon.py` | selects the qick library for the firmware, calls `qick.pyro.start_server`, keeps `Qick101` registered |
| `run.sh` | `/opt/qick-daemon/run.sh` | sets the PYNQ environment, then runs `qick_daemon.py --fw $FW` |
| `set_fw.sh` | `/opt/qick-daemon/set_fw.sh` | writes `FW=v1|v2|v2l` and restarts the service |
| `qick-daemon.service` | `/etc/systemd/system/qick-daemon.service` | runs `run.sh` as root, restarts it 10 s after it stops, enabled at boot |
| (made by `install.sh`) | `/etc/default/qick-daemon` | `FW=v1` or `FW=v2` |
| `sudoers-qick-daemon` | `/etc/sudoers.d/qick-daemon` | xilinx may start, stop, restart and `set_fw.sh v1|v2|v2l` without a password |
| `install.sh` | - | installs the files above, with dated backups, and enables the service |

## Why the notebook was needed, and what the service does instead

`import qick` on the board needs root and the environment of `/etc/profile.d/*.sh` (the PYNQ venv,
`BOARD`, `XILINX_XRT`). PYNQ's Jupyter has both (`jupyter.service` -> `/usr/local/bin/start_jupyter.sh`).
A plain SSH shell has neither and fails with `Could not import QickSoc: 'BOARD'`. `run.sh` sources the
same files as `start_jupyter.sh`, and the service runs it as root.

- **Nameserver first.** `start_server` looks for the nameserver on pippin (192.168.137.26:9090) before
  it loads the bitstream. If it is not there, the process exits and systemd tries again after 10 s,
  with no limit.
- **Nameserver restarts.** A thread checks the nameserver every 30 s and registers `Qick101` again if
  the name is gone. If the name points to a different daemon, it only logs a warning.
- **Firmware.** One process imports one qick library, so a firmware change is a restart:
  `v1` = installed qick 0.2.291, `qick_216_double_mem_goodDDs.bit`; `v2` = `/home/xilinx/qick-v2`
  (0.2.418), `qick_216_rfbv2.bit`; `v2l` (branch labdev) = the same v2 image with the lab's patched qick 0.2.450 in
  `/home/xilinx/qick-450`, for the labdev engine (docs/labdev/engine.md). The PC-side qick must match: `uv run mm-infra board fw v1|v2`
  also checks out the matching commit in `C:\python\qick` (`docs/infra_boot.md`).
- **Each start gets a new Pyro port and object id.** The worker follows this before each job
  (`MultimodeStation.refresh_soc_proxy`). Any other long-lived station must call that method, or be
  made again.

## Use

From pippin (`ssh rfsoc` is set up with a key; host entry in `~/.ssh/config`):

```
uv run mm-infra status              # all pieces; the board line shows the service state and FW
uv run mm-infra restart board
uv run mm-infra board fw v2         # stops the worker, sets v2 on both sides; refuses while a job runs
uv run mm-infra board fw v1         # back to v1, then starts the worker
uv run mm-infra board log -n 80
```

On the board:

```
systemctl status qick-daemon --no-pager
journalctl -u qick-daemon --no-pager -n 50
sudo systemctl restart qick-daemon
sudo /opt/qick-daemon/set_fw.sh v1
```

## The board notebook

Its launch cell now stops at once if the service is active: two daemons would load the FPGA at the
same time. To use the notebook (for example to try a new bitstream by hand):
`sudo systemctl stop qick-daemon`, run the notebook, and afterwards stop its kernel and
`sudo systemctl start qick-daemon`. Backup of the notebook before the change:
`QickInstrumentServer_SLAC_Bf5.ipynb.bak-20261209-before-service` (board Jupyter root).

## Install or update

Copy this folder to the board and run the installer (it does not start the service):

```
ssh rfsoc mkdir -p qick-daemon-src
scp tools/board/* rfsoc:qick-daemon-src/
ssh -t rfsoc "cd qick-daemon-src && sudo bash install.sh"
ssh rfsoc sudo -n /bin/systemctl restart qick-daemon
```

The files must have LF line ends (`.gitattributes` makes sure of this in a Windows checkout).
