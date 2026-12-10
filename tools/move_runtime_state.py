"""One-off cut-over (2026-12-09): move the live runtime state out of the main checkout.

    C:\\python\\multimode_expts\\configs\\versions\\   -> C:\\experiments\\config_versions\\
    C:\\python\\multimode_expts\\job_server\\jobs.db  -> C:\\experiments\\job_server\\jobs.db  (+ -wal, -shm)

Both are on C:, so each move is a rename (instant, no copy). The job DB rows keep their old
absolute snapshot paths; `ConfigVersionManager.resolve_local_path` finds the file in the new
archive by its name.

At each old path the script leaves a short text file (a marker). Old code that still runs (a
kernel from before the move) then fails at once instead of making a new, empty archive or DB
there: `mkdir` fails on the file `configs/versions`, and SQLite refuses the text file `jobs.db`.

It also removes the old links in the worktrees (`configs\\versions` junction,
`job_server\\jobs.db` symlink): only the links, never what they point to.

Run it from the main checkout, with the worker and the job server stopped:

    pixi run python tools/move_runtime_state.py --dry-run
    pixi run python tools/move_runtime_state.py

Checks before it changes anything: on pippin; worker lock without a live PID; no process has
the DB or its WAL open (trial rename); the targets do not exist yet.
"""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import psutil

from job_server.runtime_paths import (
    config_archive,
    is_production_pc,
    jobs_db,
    worker_lock,
)

MAIN = Path(r"C:\python\multimode_expts")
OLD_ARCHIVE = MAIN / "configs" / "versions"
OLD_DB = MAIN / "job_server" / "jobs.db"
OLD_LOCK = MAIN / "job_server" / "worker.lock"
MARKER = ("Moved on {day} to {new} (job_server/runtime_paths.py). This file is a marker: old code "
          "that still uses the old path fails here instead of starting an empty copy.\n")


def fail(msg):
    sys.exit(f"STOP: {msg}")


def in_use(paths):
    """The files of `paths` that a process holds open.

    Windows refuses to rename a file that SQLite holds open, so a trial rename (and straight
    back) is a reliable test. psutil's open_files() is not: it does not see these handles.
    """
    busy = []
    for p in paths:
        if not p.exists():
            continue
        probe = p.with_name(p.name + ".probe")
        try:
            p.rename(probe)
        except PermissionError:
            busy.append(p)
            continue
        probe.rename(p)
    return busy


def worktree_links():
    """(path, kind) of the old links in the linked worktrees."""
    out = subprocess.run(["git", "-C", str(MAIN), "worktree", "list", "--porcelain"],
                         capture_output=True, text=True, check=True).stdout
    links = []
    for line in out.splitlines():
        if not line.startswith("worktree "):
            continue
        wt = Path(line.split(" ", 1)[1])
        if wt.resolve() == MAIN.resolve():
            continue
        for rel in (Path("configs/versions"), Path("job_server/jobs.db")):
            p = wt / rel
            if p.is_junction():
                links.append((p, "junction"))
            elif p.is_symlink():
                links.append((p, "symlink"))
    return links


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="check and print the plan only")
    args = parser.parse_args()

    new_archive, new_db, new_lock = config_archive(), jobs_db(), worker_lock()
    if not is_production_pc():
        fail("not on pippin")
    if new_archive == OLD_ARCHIVE or new_db == OLD_DB:
        fail(f"the resolver still gives the old paths ({new_archive}, {new_db}): is a MULTIMODE_* "
             "variable or a .env set?")
    if not OLD_ARCHIVE.is_dir() or OLD_ARCHIVE.is_junction() or OLD_ARCHIVE.is_symlink():
        fail(f"{OLD_ARCHIVE} is not a plain folder")
    if not OLD_DB.is_file() or OLD_DB.is_symlink():
        fail(f"{OLD_DB} is not a plain file")
    for target in (new_archive, new_db, new_db.with_name("jobs.db-wal"), new_db.with_name("jobs.db-shm")):
        if target.exists():
            fail(f"{target} exists already")
    for lock in (OLD_LOCK, new_lock):
        if lock.exists():
            try:
                pid = int(lock.read_text().strip())
            except ValueError:
                pid = None
            if pid and psutil.pid_exists(pid):
                fail(f"a worker runs (PID {pid} in {lock}): `pixi run infra stop worker` first")
    db_files = [OLD_DB, OLD_DB.with_name("jobs.db-wal"), OLD_DB.with_name("jobs.db-shm")]
    busy = in_use(db_files)
    if busy:
        fail("a process holds the job DB open (" + ", ".join(p.name for p in busy) + "): stop the job "
             "server and any kernel or script with a station, then run this again.")
    links = worktree_links()

    print("plan:")
    print(f"  rename {OLD_ARCHIVE}\n      -> {new_archive}")
    for f in db_files:
        if f.exists():
            print(f"  rename {f}\n      -> {new_db.parent / f.name}")
    print(f"  marker files at {OLD_ARCHIVE} and {OLD_DB}; remove {OLD_LOCK} if present")
    for p, kind in links:
        print(f"  remove the {kind} {p} (the link only)")
    if args.dry_run:
        print("dry run: nothing changed")
        return

    new_archive.parent.mkdir(parents=True, exist_ok=True)
    new_db.parent.mkdir(parents=True, exist_ok=True)
    OLD_ARCHIVE.rename(new_archive)
    for f in db_files:
        if f.exists():
            f.rename(new_db.parent / f.name)
    OLD_LOCK.unlink(missing_ok=True)
    day = datetime.now().astimezone().date().isoformat()
    OLD_ARCHIVE.write_text(MARKER.format(day=day, new=new_archive), encoding="utf-8")
    OLD_DB.write_text(MARKER.format(day=day, new=new_db), encoding="utf-8")
    for p, kind in links:
        if kind == "junction":
            subprocess.run(["cmd", "/c", "rmdir", str(p)], check=True)  # no /s: the link only
        else:
            p.unlink()
        print(f"  removed {kind} {p}")

    n = sum(1 for _ in new_archive.rglob("*") if _.is_file())
    print(f"done: archive {new_archive} ({n} files), DB {new_db} ({new_db.stat().st_size / 2**30:.2f} GiB)")
    print("next: pixi run infra up, then pixi run infra status")


if __name__ == "__main__":
    main()
