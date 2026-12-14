# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Run tests/labdev in the labdev engine's environment: `uv run tools/test_labdev.py [pytest args]`.

With no test path in the args it runs tests/labdev; with no -n it runs in parallel (-n 8; `-n 0` for one process).

tests/labdev needs qick 0.2.450 (tProc v2) and the labdev package. The repo's uv env has ../qick (v1), so these
tests cannot run there (tests/conftest.py skips the folder in that env). This script runs pytest in a uv-cached
env made from the engine's own requirement files, the same set `docs/labdev/engine.md` installs on the engine:

    <labdev>/requirements.txt + requirements-labdev.txt + pytest + pytest-xdist

<labdev> is the qubit-measurement checkout beside this repo (`../qubit-measurement`, like `../qick`), or $LABDEV_REPO.
tests/labdev/conftest.py puts it on sys.path. The first run resolves and installs (about a minute); later runs reuse
the cached env. The inline metadata above makes `uv run` start this script without the repo's env.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    labdev = Path(os.environ.get("LABDEV_REPO", REPO.parent / "qubit-measurement")).resolve()
    if not (labdev / "labdev" / "__init__.py").is_file():
        print(f"labdev checkout not found at {labdev}; clone SchusterLab/qubit-measurement there or set LABDEV_REPO",
              file=sys.stderr)
        return 2
    args = sys.argv[1:]
    if not any(a.replace("\\", "/").startswith("tests/") for a in args):
        args = ["tests/labdev", *args]
    if not any(a == "-n" or a.startswith("-n") and a[2:].isalnum() or a.startswith("--numprocesses") for a in args):
        args = ["-n", "8", *args]  # pytest-xdist: about 1 minute instead of 3. Not "auto": 32 workers ran out of memory here
    cmd = ["uv", "run", "--no-project", "--python", "3.12",
           "--with-requirements", str(labdev / "requirements.txt"),
           "--with-requirements", str(REPO / "requirements-labdev.txt"),
           "--with", "pytest", "--with", "pytest-xdist",
           "--", "python", "-m", "pytest", *args]
    env = {**os.environ, "LABDEV_REPO": str(labdev)}
    env.pop("VIRTUAL_ENV", None)  # do not let uv think the repo's env is meant
    return subprocess.call(cmd, cwd=REPO, env=env)


if __name__ == "__main__":
    sys.exit(main())
