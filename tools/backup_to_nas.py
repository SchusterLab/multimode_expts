"""Nightly push backup from pippin to the Synology NAS (slabnas).

Replaces the NAS pull script (`~/bin/pippin_backup.sh` on slabnas), paused on 2026-11-09
because the SLAC jump host stopped accepting the key. Same steps, same NAS folders, so
each run copies only what changed:

    1. C:\\experiments                              -> Multimode/BF5_expts_autosync
       It holds the config version archive too (config_versions\\, since 2026-12-09;
       job_server/runtime_paths.py). The live job DB files are left out: step 2.
    2. the job DB (SQLite online snapshot)          -> Multimode/BF5_jobs_db_pippin/jobs.db
    3. retired jobs*.db* files in C:\\python        -> Multimode/BF5_jobs_db_pippin/
       (copied once, never overwritten)

Before 2026-12-09 the config archive was in the checkout and went to Multimode/BF5_config_versions;
that NAS folder stays as it is, with the versions up to then.

Copy only: files deleted on pippin stay on the NAS.

Transport: the rclone remote `slabnas`, sftp through `ssh slabnas` to DSM's SFTP service
(Control Panel > File Services > FTP > SFTP; on since 2026-12-01). DSM's sftp root is the
list of shared folders, so the path is /slab/Multimode, not /volume1/slab/Multimode.
    rclone config create slabnas sftp ssh "C:/Windows/System32/OpenSSH/ssh.exe -o BatchMode=yes slabnas" \
        shell_type unix
rclone itself: `pixi global install rclone`.

Keep the load on the NAS low (4 GB RAM). On 2026-12-01 a first run with 8 transfers and
16 checkers, each with its own `rclone serve sftp` process on the NAS, stopped the NAS
services within two minutes; the NAS had to be restarted.

Logs: one run log per run in C:\\python\\backup_logs\\, and one summary line per run in
C:\\python\\backup_logs\\daily.log and C:\\experiments\\backup_daily.log.

Schedule: the Windows Task Scheduler task "Multimode NAS backup", daily at 00:00, only when
slab is logged on (a disconnected RDP session is enough). Its action, in C:\\python\\multimode_expts:
    conhost.exe --headless cmd.exe /c C:\\Users\\slab\\.pixi\\bin\\pixi.exe run python
        tools\\backup_to_nas.py >> C:\\python\\backup_logs\\task_output.log 2>&1
The task result in the Task Scheduler is 0 even when the run fails: read the summary line.
Run long backups from the Task Scheduler, not as a background task of an agent session:
Claude Code stops its background tasks when free memory is low, and on 2026-12-02 this
stopped the first full run.

Usage (stdlib only):
    pixi run python tools/backup_to_nas.py            # real run
    pixi run python tools/backup_to_nas.py --dry-run  # list what would be copied
"""
import argparse
import msvcrt
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from job_server.runtime_paths import config_archive, jobs_db

NAS = "slabnas:/slab/Multimode"
EXPERIMENTS = Path(r"C:\experiments")
PYTHON_DIR = Path(r"C:\python")
JOBS_DB = jobs_db()
SNAPSHOT = Path(r"C:\python\jobs_db_snapshot\jobs.db")
LOG_DIR = Path(r"C:\python\backup_logs")
DAILY_LOGS = [LOG_DIR / "daily.log", EXPERIMENTS / "backup_daily.log"]
KEEP_LOGS_DAYS = 90

# Compare by size + modification time only: no per-file hashes.
RCLONE_OPTS = ["--sftp-disable-hashcheck", "--transfers", "2", "--checkers", "4",
               "--retries", "3", "--low-level-retries", "20", "--stats", "10m",
               "--stats-one-line", "--log-level", "INFO"]

# The config archive inside EXPERIMENTS, for the "cfg" count of the summary line.
CONFIG_PREFIX = config_archive().relative_to(EXPERIMENTS).as_posix() + "/"
# The live job DB inside EXPERIMENTS: never copied as a file (step 2 snapshots it).
LIVE_DB = JOBS_DB.relative_to(EXPERIMENTS).as_posix()
LIVE_DB_FILTERS = [x for name in ("", "-wal", "-shm") for x in ("--filter", f"- /{LIVE_DB}{name}")]
LIVE_DB_FILTERS += ["--filter", f"- /{JOBS_DB.parent.relative_to(EXPERIMENTS).as_posix()}/worker.lock"]


def rclone_exe():
    exe = shutil.which("rclone") or str(Path.home() / ".pixi" / "bin" / "rclone.exe")
    if not Path(exe).exists():
        raise SystemExit("rclone not found: run `pixi global install rclone`")
    return exe


def log(path, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y/%m/%d %H:%M:%S} === {text}\n")


def rclone(path, *args, dry_run=False):
    cmd = [rclone_exe(), *args, *RCLONE_OPTS, "--log-file", str(path)]
    if dry_run:
        cmd.append("--dry-run")
    return subprocess.run(cmd).returncode == 0


def snapshot_jobs_db(path):
    """Consistent copy of the live job DB (SQLite online backup; safe while the server writes)."""
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    tmp = SNAPSHOT.with_name(SNAPSHOT.name + ".tmp")
    tmp.unlink(missing_ok=True)
    t0 = time.time()
    src = sqlite3.connect(JOBS_DB, timeout=60)
    dst = sqlite3.connect(tmp)
    src.backup(dst)
    src.close()
    dst.execute("PRAGMA journal_mode=DELETE")  # one self-contained file
    check = dst.execute("PRAGMA quick_check").fetchone()[0]
    dst.close()
    if check != "ok":
        raise RuntimeError(f"quick_check failed: {check}")
    os.replace(tmp, SNAPSHOT)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"snapshot ok: {SNAPSHOT.stat().st_size / 2**20:.0f} MiB in {time.time() - t0:.0f}s\n")


TS = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d) ")
STEP = re.compile(r"^\S+ \S+ === (.*)$")
COPIED = re.compile(r" INFO  : (.*): (?:Multi-thread )?Copied \((new|replaced existing)\)")
STATS = re.compile(r" INFO  :\s+(\d[\d.]* \S+) / \d[\d.]* \S+, ")
BAD = re.compile(r" (ERROR|CRITICAL) *: |=== snapshot FAILED")


def summary(path):
    """One line for daily.log, from a run log (same format as the old NAS summary)."""
    steps, step = {}, None
    first = last = None
    exit_code, snap, nbad = "?", None, 0
    for line in open(path, encoding="utf-8", errors="replace"):
        m = TS.match(line)
        if m:
            t = datetime.strptime(m.group(1), "%Y/%m/%d %H:%M:%S")
            first = first or t
            last = t
        if BAD.search(line):
            nbad += 1
        m = STEP.match(line)
        if m:
            step = m.group(1).strip()
            if step.startswith("exit code:"):
                exit_code = step.split(":", 1)[1].strip()
            else:
                steps[step] = {"new": [], "upd": 0, "bytes": "0 B"}
            continue
        if line.startswith("snapshot ok:"):
            snap = line.split(":", 1)[1].split(" in ")[0].strip()
        if step not in steps:
            continue
        m = COPIED.search(line)
        if m:
            if m.group(2) == "new":
                steps[step]["new"].append(m.group(1))
            else:
                steps[step]["upd"] += 1
            continue
        m = STATS.search(line)
        if m:
            steps[step]["bytes"] = m.group(1)

    def newest(name):
        # Newest modification time among the new files of this step: when data last
        # arrived on pippin, not when it was copied.
        best = None
        for rel in steps[name]["new"]:
            try:
                t = (EXPERIMENTS / rel).stat().st_mtime
            except OSError:
                continue
            if best is None or t > best[0]:
                best = (t, rel)
        if best is None:
            return "newest -"
        return f"newest {datetime.fromtimestamp(best[0]):%Y-%m-%d %H:%M} {best[1]}"

    start = f"{first:%Y-%m-%d %H:%M}" if first else path.name
    dur = f"{round((last - first).total_seconds() / 60)}m" if first and last else "?"
    parts = [f"{start} {dur} exit={exit_code} errors={nbad}"]
    if "experiments" in steps:
        d = steps["experiments"]
        parts.append(f"expts +{len(d['new'])} new {d['upd']} upd {d['bytes']}, " + newest("experiments"))
        parts.append(f"cfg +{sum(rel.startswith(CONFIG_PREFIX) for rel in d['new'])} new")
    else:
        parts.append("expts MISSING")
    parts.append("jobs.db " + (snap or "FAILED"))
    return " | ".join(parts)


def run(dry_run):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"{datetime.now():%Y%m%d-%H%M%S}{'-dryrun' if dry_run else ''}.log"
    ok = True

    log(path, "experiments")
    # --min-age 1h: skip files that may still be open for writing.
    ok &= rclone(path, "copy", str(EXPERIMENTS), f"{NAS}/BF5_expts_autosync", "--min-age", "1h",
                 *LIVE_DB_FILTERS, dry_run=dry_run)

    log(path, "jobs.db snapshot")
    if dry_run:
        log(path, "snapshot skipped (dry run)")
    else:
        try:
            snapshot_jobs_db(path)
            ok &= rclone(path, "copyto", str(SNAPSHOT), f"{NAS}/BF5_jobs_db_pippin/jobs.db")
        except Exception as exc:  # report it in the log and the summary, then go on
            log(path, f"snapshot FAILED: {exc!r}")
            ok = False

    log(path, "rotated jobs DB archives")
    # Retired DB files in C:\python (e.g. jobs.db.bak-<date>): copy once, never overwrite.
    # Retired DB files beside the live one in C:\experiments go with step 1.
    ok &= rclone(path, "copy", str(PYTHON_DIR), f"{NAS}/BF5_jobs_db_pippin", "--max-depth", "1",
                 "--ignore-existing", "--min-age", "1h",
                 "--filter", "+ /jobs*.db*", "--filter", "- *", dry_run=dry_run)

    log(path, f"exit code: {0 if ok else 1}")
    line = summary(path)
    print(line)
    if not dry_run:
        for daily in DAILY_LOGS:
            try:
                with open(daily, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError as exc:
                print(f"could not write {daily}: {exc!r}", file=sys.stderr)
    cutoff = time.time() - KEEP_LOGS_DAYS * 86400
    for old in LOG_DIR.glob("2*.log"):
        if old.stat().st_mtime < cutoff:
            old.unlink()
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list what would be copied")
    args = parser.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    # One run at a time: a second run exits at once.
    lock = open(LOG_DIR / "backup.lock", "w")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("another backup run holds the lock; exit")
        return 0
    return run(args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
