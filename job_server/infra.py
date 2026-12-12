"""Start, check and stop the measurement infrastructure on pippin, in order.

    uv run mm-infra status                 one line per piece; exit code 0 only if all are up
    uv run mm-infra up                     start what is not up, in order, and wait for each
    uv run mm-infra restart worker         (or server, nameserver, board)
    uv run mm-infra stop worker            (or server, nameserver, board)
    uv run mm-infra board fw v2            start of a v2 slot: stop the worker, v2 on the board and
                                          in C:/python/qick
    uv run mm-infra board fw v1            end of the slot: v1 on the board and in C:/python/qick,
                                          then `up` (starts the worker again)
    uv run mm-infra board log              last lines of the board daemon log

The pieces, in start order:

1. nameserver  Pyro nameserver, port 9090 (`uv run mm-nameserver`)
2. board       QICK daemon on the RFSoC (systemd `qick-daemon`, see tools/board/README.md);
               it registers Qick101 on the nameserver
3. server      job server (FastAPI), 127.0.0.1:8000 (`uv run mm-server`)
4. worker      job worker (`uv run mm-worker`); it renews its Qick101 proxy before each job
               (`MultimodeStation.refresh_soc_proxy`), so a board restart needs no worker restart

`up` starts each missing piece on pippin in its own detached psmux session (mm-nameserver,
mm-server, mm-worker; attach with `psmux attach -t <name>`) and the board daemon over
`ssh rfsoc`. A piece that is already up is left alone, also when another session started it.
`stop` and `restart` of the worker and the server refuse while a job runs (`--force` to override).

Only the main checkout may start pieces: the worker runs the code of main.

Firmware: the board daemon loads v1 or v2 (tools/board/README.md). The PC side must import the
matching qick, and all checkouts import the one in C:/python/qick (pyproject: `../qick`), so
`board fw` also checks out the matching qick commit there. The worker stays stopped while the
board is on v2: it follows a board restart, so it would run our v1 programs on v2. `up` (also the
boot autostart) and `restart worker` check this: they do not start the worker unless the board
has FW=v1 and C:/python/qick is at v1 (labdev's v2l counts as not v1).
Doc: docs/infra_boot.md.
"""

import argparse
import ctypes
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
# Long-running pieces run as `python -m`, not as the mm-*.exe console scripts: Windows locks a
# running .exe, and `uv sync` must replace those when it installs the project again (2026-12-09).
ENTRY_POINTS = {"nameserver": "python -m job_server.nameserver", "server": "python -m job_server.server",
                "worker": "python -m job_server.worker"}
WAIT_S = {"nameserver": 30, "board": 120, "server": 60, "worker": 90}
QICK_REPO = REPO.parent / "qick"
QICK_COMMITS = {"v1": "645f8905cc51cfa335c530d1cfc432fb1740c006",  # qick 0.2.291
                "v2": "fc183845719958f05ee0fd8156ae9fe59b90a3ac"}  # qick 0.2.418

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


def qick_head():
    r = subprocess.run(["git", "-C", str(QICK_REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip()


def qick_fw():
    """'v1' or 'v2' for the commit checked out in C:\\python\\qick, or its short hash."""
    head = qick_head()
    return next((fw for fw, commit in QICK_COMMITS.items() if commit == head), head[:8] or "?")


def board_service_state():
    """systemctl state of qick-daemon on the board ('active', 'inactive', ...) or 'ssh failed'."""
    r = subprocess.run(BOARD_SSH + ["systemctl is-active qick-daemon; cat /etc/default/qick-daemon"],
                       capture_output=True, text=True, timeout=20)
    if r.returncode not in (0, 3):  # 3: not active
        return "ssh failed", ""
    lines = r.stdout.split()
    return (lines[0] if lines else "unknown"), (lines[1] if len(lines) > 1 else "")


def worker_blocked():
    """Why the worker must not start now, or None. It runs our v1 programs, so it needs v1 on the
    board (`FW=v1` in /etc/default/qick-daemon) and v1 qick on the PC. Any other firmware (v2, or
    labdev's v2l) or an unreadable board blocks it."""
    service, fw = board_service_state()
    if service == "ssh failed":
        return "cannot read the board's firmware over `ssh rfsoc`"
    if fw != "FW=v1":
        return f"the board is on {fw.removeprefix('FW=') or 'unknown firmware'}, not v1"
    if qick_fw() != "v1":
        return f"C:/python/qick is at {qick_fw()}, not v1"
    return None


def check_board():
    service, fw = board_service_state()
    try:
        uri = Pyro4.locateNS(NS_HOST, NS_PORT).lookup(SOC_NAME)
    except Exception:
        return False, f"{SOC_NAME} not on the nameserver; board service: {service} {fw}"
    fw = f"{fw}, PC qick {qick_fw()}"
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
    # PYTHONUTF8: also when the psmux server is older than the user variable (docs/infra_boot.md).
    cmd = f"$env:PYTHONUTF8 = '1'; Set-Location '{REPO}'; uv run {ENTRY_POINTS[piece]}"
    # Clear the inherited "ignore Ctrl-C" flag (set when we run from SSH, rex or the Task
    # Scheduler): psmux and its panes inherit it, and then Ctrl+C never reaches the piece.
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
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


def terminate(pids, what, session=None):
    """Stop `pids`. If Windows refuses (the process runs with more rights, for example started
    from an elevated or SSH shell), send Ctrl+C into its psmux `session` instead."""
    procs, denied = [], []
    for pid in pids:
        try:
            p = psutil.Process(pid)
            procs.append(p)
            parent = p.parent()  # the launcher (`uv run` / the mm-* .exe), if any
            p.terminate()
            if parent and parent.name().lower().startswith(("uv", "mm-")):
                procs.append(parent)
                parent.terminate()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            if session is None or psmux("has-session", "-t", session).returncode != 0:
                sys.exit(f"access denied to {what} PID {pid}, and no psmux session to send Ctrl+C to")
            print(f"  access denied to PID {pid}: sending Ctrl+C into psmux session {session}")
            psmux("send-keys", "-t", session, "C-c")
            procs = [q for q in procs if q.pid != pid]
            denied.append(pid)
    _, alive = psutil.wait_procs(procs, timeout=20)
    deadline = time.time() + 20  # wait() on a process we may not open is refused: poll instead
    while denied and time.time() < deadline:
        denied = [pid for pid in denied if psutil.pid_exists(pid)]
        time.sleep(0.5)
    if alive or denied:
        sys.exit(f"{what} still runs (PID {', '.join(str(x) for x in [p.pid for p in alive] + denied)})")
    print(f"  stopped {what} (PID {', '.join(str(p) for p in pids) or '-'})")


def stop(piece, force=False):
    if piece in ("worker", "server") and job_running() and not force:
        sys.exit(f"a job is running: not stopping the {piece} (--force to stop it anyway)")
    if piece == "board":
        r = subprocess.run(BOARD_SSH + ["sudo -n /bin/systemctl stop qick-daemon"], capture_output=True, text=True)
        print("  stopped qick-daemon on the board" if r.returncode == 0 else f"  board stop failed: {r.stderr.strip()}")
        return
    if piece == "worker":
        pid = worker_pid()
        terminate([pid] if pid else [], "worker", SESSIONS[piece])
    elif piece == "server":
        terminate(pids_listening(SERVER_PORT), "server", SESSIONS[piece])
    elif piece == "nameserver":
        terminate(pids_listening(NS_PORT), "nameserver", SESSIONS[piece])
    if psmux("has-session", "-t", SESSIONS[piece]).returncode == 0:
        psmux("kill-session", "-t", SESSIONS[piece])


def checkout_qick(fw):
    dirty = subprocess.run(["git", "-C", str(QICK_REPO), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit(f"{QICK_REPO} has changes in tracked files; not checking out a commit:\n{dirty}")
    r = subprocess.run(["git", "-C", str(QICK_REPO), "checkout", "-q", QICK_COMMITS[fw]],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"git checkout in {QICK_REPO} failed: {r.stderr.strip()}")
    print(f"  {QICK_REPO} at {fw} ({QICK_COMMITS[fw][:8]})")


def set_firmware(fw):
    """v2: stop the worker, v2 on the board and in the qick repo. v1: the reverse, then `up`."""
    if job_running():
        sys.exit("a job is running: not changing the firmware now")
    require_main_checkout()
    if fw == "v2" and worker_pid() is not None:
        stop("worker")
    r = subprocess.run(BOARD_SSH + [f"sudo -n /opt/qick-daemon/set_fw.sh {fw}"], text=True)
    if r.returncode != 0:
        sys.exit(f"set_fw.sh {fw} on the board failed (exit {r.returncode})")
    checkout_qick(fw)  # before the worker starts again: it imports qick at its start
    time.sleep(5)
    wait_up("board")
    if fw == "v1":
        up()
        sys.exit(status())
    print("  the worker stays stopped while the board is on v2. At the end: uv run mm-infra board fw v1")


def up():
    require_main_checkout()
    for piece in PIECES:
        ok, detail = CHECKS[piece]()
        if ok:
            print(f"  {piece} already up: {detail}")
            continue
        if piece == "worker" and (why := worker_blocked()):
            print(f"  worker not started: {why}. To run v1 jobs: uv run mm-infra board fw v1")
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
    u = sub.add_parser("up")
    u.add_argument("--retries", type=int, default=0,
                   help="try again this many times when a piece does not come up (boot autostart)")
    u.add_argument("--retry-wait", type=float, default=120, help="seconds between tries")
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
        for attempt in range(args.retries + 1):
            try:
                up()
                break
            except SystemExit as exc:  # a piece did not come up in time
                print(f"  [{time.strftime('%Y-%m-%d %H:%M:%S')}] up, try {attempt + 1}: {exc}", flush=True)
                if attempt == args.retries:
                    break
                time.sleep(args.retry_wait)
        sys.exit(status())
    if args.cmd == "stop":
        stop(args.piece, args.force)
    elif args.cmd == "restart":
        if args.piece != "board":
            require_main_checkout()
        if args.piece == "worker" and (why := worker_blocked()):
            sys.exit(f"not starting the worker: {why}")
        stop(args.piece, args.force)
        if args.piece == "board":
            start_board()
        else:
            start_local(args.piece)
        wait_up(args.piece)
    elif args.cmd == "board" and args.board_cmd == "fw":
        set_firmware(args.fw)
    elif args.cmd == "board" and args.board_cmd == "log":
        subprocess.run(BOARD_SSH + [f"journalctl -u qick-daemon --no-pager -o short-iso -n {args.n}"])


if __name__ == "__main__":
    main()
