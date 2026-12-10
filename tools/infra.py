"""Start, check and stop the measurement infrastructure on pippin, in order.

    pixi run infra status                 one line per piece; exit code 0 only if all are up
    pixi run infra up                     start what is not up, in order, and wait for each
    pixi run infra restart worker         (or server, nameserver, board)
    pixi run infra stop worker            (or server, nameserver, board)
    pixi run infra board fw v1|v2         select the board firmware (restarts the board daemon)
    pixi run infra board log              last lines of the board daemon log

The pieces, in start order:

1. nameserver  Pyro nameserver, port 9090 (`pixi run nameserver`)
2. board       QICK daemon on the RFSoC (systemd `qick-daemon`, see tools/board/README.md);
               it registers Qick101 on the nameserver
3. server      job server (FastAPI), 127.0.0.1:8000 (`pixi run server`)
4. worker      job worker (`pixi run worker`); it renews its Qick101 proxy before each job
               (`MultimodeStation.refresh_soc_proxy`), so a board restart needs no worker restart

`up` starts each missing piece on pippin in its own detached psmux session (mm-nameserver,
mm-server, mm-worker; attach with `psmux attach -t <name>`) and the board daemon over
`ssh rfsoc`. A piece that is already up is left alone, also when another session started it.
`stop` and `restart` of the worker and the server refuse while a job runs (`--force` to override).

Only the main checkout may start pieces: the worker runs the code of main.
Doc: docs/infra_boot.md.
"""

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil
import Pyro4

from job_server.runtime_paths import worker_lock

REPO = Path(__file__).resolve().parents[1]
NS_HOST, NS_PORT = "192.168.137.26", 9090
SOC_NAME = "Qick101"
SERVER_URL = "http://127.0.0.1:8000"
SERVER_PORT = 8000
WORKER_LOCK = worker_lock()
BOARD_SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "rfsoc"]
PIECES = ["nameserver", "board", "server", "worker"]
SESSIONS = {"nameserver": "mm-nameserver", "server": "mm-server", "worker": "mm-worker"}
PIXI_TASKS = {"nameserver": "nameserver", "server": "server", "worker": "worker"}
WAIT_S = {"nameserver": 30, "board": 120, "server": 60, "worker": 90}

Pyro4.config.SERIALIZER = "pickle"
Pyro4.config.PICKLE_PROTOCOL_VERSION = 4
Pyro4.config.COMMTIMEOUT = 5


# ---------------------------------------------------------------------------
# Checks: each returns (ok, detail)
# ---------------------------------------------------------------------------

def tcp_open(host, port, timeout=2.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_nameserver():
    try:
        names = Pyro4.locateNS(NS_HOST, NS_PORT).list()
    except Exception as e:
        return False, f"not reachable at {NS_HOST}:{NS_PORT} ({type(e).__name__})"
    return True, f"{NS_HOST}:{NS_PORT}, names: {', '.join(n for n in names if n != 'Pyro.NameServer') or 'none'}"


def board_service_state():
    """systemctl state of qick-daemon on the board ('active', 'inactive', ...) or 'ssh failed'."""
    r = subprocess.run(BOARD_SSH + ["systemctl is-active qick-daemon; cat /etc/default/qick-daemon"],
                       capture_output=True, text=True, timeout=20)
    if r.returncode not in (0, 3):  # 3: not active
        return "ssh failed", ""
    lines = r.stdout.split()
    return (lines[0] if lines else "unknown"), (lines[1] if len(lines) > 1 else "")


def check_board():
    service, fw = board_service_state()
    try:
        uri = Pyro4.locateNS(NS_HOST, NS_PORT).lookup(SOC_NAME)
    except Exception:
        return False, f"{SOC_NAME} not on the nameserver; board service: {service} {fw}"
    loc = uri.location  # "host:port"
    host, port = loc.rsplit(":", 1)
    if not tcp_open(host, int(port)):
        return False, f"{SOC_NAME} registered at {loc} but the port is closed; board service: {service} {fw}"
    return True, f"{SOC_NAME} at {loc}; board service: {service} {fw}"


def server_health():
    try:
        with urllib.request.urlopen(SERVER_URL + "/health", timeout=3) as r:
            return json.loads(r.read())
    except Exception:
        return None


def check_server():
    h = server_health()
    if h is None:
        return False, f"no answer at {SERVER_URL}/health"
    return True, f"{SERVER_URL}, pending {h.get('pending_jobs')}, running {h.get('running_jobs')}"


def worker_pid():
    """PID of the running worker from its lock file, or None."""
    try:
        pid = int(WORKER_LOCK.read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if psutil.pid_exists(pid) else None


def check_worker():
    pid = worker_pid()
    if pid is None:
        return False, f"not running (no live PID in {WORKER_LOCK})"
    started = time.strftime("%m-%d %H:%M", time.localtime(psutil.Process(pid).create_time()))
    return True, f"PID {pid}, started {started}"


CHECKS = {"nameserver": check_nameserver, "board": check_board, "server": check_server, "worker": check_worker}


# ---------------------------------------------------------------------------
# Start / stop
# ---------------------------------------------------------------------------

def require_main_checkout():
    if not (REPO / ".git").is_dir():
        sys.exit(f"{REPO} is a worktree. Start the pieces from the main checkout: the worker runs main's code.")


def psmux(*args):
    return subprocess.run(["psmux", *args], capture_output=True, text=True)


def start_local(piece):
    session = SESSIONS[piece]
    if psmux("has-session", "-t", session).returncode == 0:
        psmux("kill-session", "-t", session)  # a leftover session whose process has exited
    cmd = f"Set-Location '{REPO}'; pixi run {PIXI_TASKS[piece]}"
    r = psmux("new-session", "-d", "-s", session, "--", "pwsh", "-NoLogo", "-NoExit", "-Command", cmd)
    if r.returncode != 0:
        sys.exit(f"psmux could not start {session}: {r.stderr.strip()}")
    print(f"  started {piece} in psmux session {session}")


def start_board():
    service, _ = board_service_state()
    if service == "ssh failed":
        sys.exit("cannot reach the board with `ssh rfsoc` (see tools/board/README.md)")
    if service == "active":
        # Running but not registered (for example the nameserver restarted): its watcher
        # registers again within 30 s. Wait for that.
        print("  board daemon is active; waiting for it to register")
        return
    r = subprocess.run(BOARD_SSH + ["sudo -n /bin/systemctl start qick-daemon"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"board start failed: {r.stderr.strip()}")
    print("  started qick-daemon on the board")


def wait_up(piece):
    deadline = time.time() + WAIT_S[piece]
    while time.time() < deadline:
        ok, detail = CHECKS[piece]()
        if ok:
            print(f"  {piece} up: {detail}")
            return
        time.sleep(2)
    sys.exit(f"{piece} did not come up in {WAIT_S[piece]} s: {CHECKS[piece]()[1]}")


def job_running():
    h = server_health()
    return bool(h and h.get("running_jobs"))


def pids_listening(port):
    """Python processes that listen on `port`. Not others: tailscaled also listens on 8000 (Tailscale serve)."""
    pids = {c.pid for c in psutil.net_connections(kind="tcp")
            if c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN and c.pid}
    return {pid for pid in pids if psutil.Process(pid).name().lower().startswith("python")}


def terminate(pids, what):
    procs = []
    for pid in pids:
        try:
            p = psutil.Process(pid)
            procs.append(p)
            parent = p.parent()  # the `pixi run` wrapper, if any
            p.terminate()
            if parent and parent.name().lower().startswith("pixi"):
                procs.append(parent)
                parent.terminate()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=10)
    print(f"  stopped {what} (PID {', '.join(str(p.pid) for p in procs) or '-'})")


def stop(piece, force=False):
    if piece in ("worker", "server") and job_running() and not force:
        sys.exit(f"a job is running: not stopping the {piece} (--force to stop it anyway)")
    if piece == "board":
        r = subprocess.run(BOARD_SSH + ["sudo -n /bin/systemctl stop qick-daemon"], capture_output=True, text=True)
        print("  stopped qick-daemon on the board" if r.returncode == 0 else f"  board stop failed: {r.stderr.strip()}")
        return
    if piece == "worker":
        pid = worker_pid()
        terminate([pid] if pid else [], "worker")
    elif piece == "server":
        terminate(pids_listening(SERVER_PORT), "server")
    elif piece == "nameserver":
        terminate(pids_listening(NS_PORT), "nameserver")
    if psmux("has-session", "-t", SESSIONS[piece]).returncode == 0:
        psmux("kill-session", "-t", SESSIONS[piece])


def up():
    require_main_checkout()
    for piece in PIECES:
        ok, detail = CHECKS[piece]()
        if ok:
            print(f"  {piece} already up: {detail}")
            continue
        start_board() if piece == "board" else start_local(piece)
        wait_up(piece)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def status():
    all_ok = True
    for piece in PIECES:
        ok, detail = CHECKS[piece]()
        all_ok &= ok
        print(f"{'UP  ' if ok else 'DOWN'}  {piece:<10s} {detail}")
    return 0 if all_ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("up")
    for name in ("stop", "restart"):
        p = sub.add_parser(name)
        p.add_argument("piece", choices=PIECES)
        p.add_argument("--force", action="store_true", help="also while a job runs")
    b = sub.add_parser("board")
    bsub = b.add_subparsers(dest="board_cmd", required=True)
    bsub.add_parser("fw").add_argument("fw", choices=["v1", "v2"])
    bsub.add_parser("log").add_argument("-n", type=int, default=40)
    args = parser.parse_args()

    if args.cmd == "status":
        sys.exit(status())
    if args.cmd == "up":
        up()
        sys.exit(status())
    if args.cmd == "stop":
        stop(args.piece, args.force)
    elif args.cmd == "restart":
        if args.piece != "board":
            require_main_checkout()
        stop(args.piece, args.force)
        if args.piece == "board":
            start_board()
        else:
            start_local(args.piece)
        wait_up(args.piece)
    elif args.cmd == "board" and args.board_cmd == "fw":
        if job_running():
            sys.exit("a job is running: not changing the firmware now")
        r = subprocess.run(BOARD_SSH + [f"sudo -n /opt/qick-daemon/set_fw.sh {args.fw}"], text=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
        print(f"  board firmware {args.fw}: the PC-side qick must match "
              f"({'0.2.291, main env' if args.fw == 'v1' else '0.2.418, v2 env'})")
        time.sleep(5)
        wait_up("board")
    elif args.cmd == "board" and args.board_cmd == "log":
        subprocess.run(BOARD_SSH + [f"journalctl -u qick-daemon --no-pager -o short-iso -n {args.n}"])


if __name__ == "__main__":
    main()
