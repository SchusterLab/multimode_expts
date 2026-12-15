# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Make a worktree for a labdev topic: `uv run tools/new_worktree.py <owner> <topic> [--base origin/labdev] [--no-sync]`.

Creates ../mm-labdev-<owner>-<topic> on a new branch labdev-<owner>/<topic> from the latest <base>. The worktree sits
beside this checkout, because pyproject.toml takes qick from ../qick. Copies this checkout's .env (gitignored, per
machine) if there is one, then runs `uv sync` there (a few seconds with a warm uv cache; minutes on a cold one, so an
agent with a 2-minute command limit runs this in the background). The branch does not track <base>: push it with
`git push -u origin HEAD`, never to labdev or main.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def run(*cmd: str, cwd: Path = REPO) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("owner", help="who owns the branch, e.g. guan")
    p.add_argument("topic", help="short topic, e.g. kerr-replace")
    p.add_argument("--base", default="origin/labdev", help="start point (default origin/labdev)")
    p.add_argument("--no-sync", action="store_true", help="skip uv sync")
    a = p.parse_args()

    path = REPO.parent / f"mm-labdev-{a.owner}-{a.topic}"
    branch = f"labdev-{a.owner}/{a.topic}"
    if path.exists():
        print(f"{path} exists already", file=sys.stderr)
        return 1
    if a.base.startswith("origin/"):
        run("git", "fetch", "origin")
    run("git", "worktree", "add", "--no-track", "-b", branch, str(path), a.base)
    if (REPO / ".env").is_file():
        shutil.copy2(REPO / ".env", path / ".env")
        print(f"copied .env from {REPO}")
    if not a.no_sync:
        run("uv", "sync", cwd=path)
    print(f"\nworktree: {path}\nbranch:   {branch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
