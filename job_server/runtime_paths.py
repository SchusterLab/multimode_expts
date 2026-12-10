"""Where the live runtime state is: the config version archive, the job database, the worker lock.

On the measurement PC (pippin) the three are in ``C:\\experiments``, beside the data:

    C:\\experiments\\config_versions\\   the config version archive (hardware_config/, ...)
    C:\\experiments\\job_server\\jobs.db  the job database (SQLite, WAL beside it)
    C:\\experiments\\job_server\\worker.lock

So one nightly backup covers them, and every checkout (main or a worktree) uses the same
files with no links in the checkout. Off pippin (laptops, mock mode) the defaults are the
gitignored places inside the checkout: ``configs/versions/``, ``job_server/jobs.db``,
``job_server/worker.lock``.

A variable overrides the default, from the environment or the checkout's ``.env``
(``job_server/local_env.py``): ``MULTIMODE_CONFIG_ARCHIVE``, ``MULTIMODE_JOBS_DB``,
``MULTIMODE_WORKER_LOCK``. Doc: ``docs/infra_boot.md``.
"""

import os
import socket
from pathlib import Path

from job_server.local_env import load_env

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPPIN_HOSTNAME = "pippin-meas"
PIPPIN_ROOT = Path("C:/experiments")

CONFIG_ARCHIVE_VAR = "MULTIMODE_CONFIG_ARCHIVE"
JOBS_DB_VAR = "MULTIMODE_JOBS_DB"
WORKER_LOCK_VAR = "MULTIMODE_WORKER_LOCK"


def is_production_pc() -> bool:
    """Whether this is the measurement PC (pippin)."""
    return socket.gethostname() == PIPPIN_HOSTNAME


def _resolve(var: str, pippin_default: Path, checkout_default: Path) -> Path:
    load_env()
    raw = os.environ.get(var)
    if raw:
        return Path(raw)
    return pippin_default if is_production_pc() else checkout_default


def config_archive() -> Path:
    """The config version archive (it holds hardware_config/, multiphoton_config/, ...)."""
    return _resolve(CONFIG_ARCHIVE_VAR, PIPPIN_ROOT / "config_versions", REPO_ROOT / "configs" / "versions")


def jobs_db() -> Path:
    """The job database file."""
    return _resolve(JOBS_DB_VAR, PIPPIN_ROOT / "job_server" / "jobs.db", REPO_ROOT / "job_server" / "jobs.db")


def worker_lock() -> Path:
    """The lock file of the one worker that may run (it holds the worker's PID)."""
    return _resolve(WORKER_LOCK_VAR, PIPPIN_ROOT / "job_server" / "worker.lock",
                    REPO_ROOT / "job_server" / "worker.lock")
