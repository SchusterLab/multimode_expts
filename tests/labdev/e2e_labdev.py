"""End to end through labdev's real engine, with nothing real: a private Postgres (pgserver), the bf5sim setup imported
with the pinned calibration as values, `labdev engine bf5sim` as a process, `labdev submit ... mmlab.jobs:run` from a
snapshot of this branch (one commit, no remote: bf5sim takes `job_repos: any`). Checks the job's run in the store.

    PYTHONPATH=. python tests/labdev/e2e_labdev.py ../labdev       (a labdev checkout, branch engine/bf5, committed)

Not collected by pytest (it starts processes and needs a labdev checkout beside this repository).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LABDEV = Path(sys.argv[1] if len(sys.argv) > 1 else REPO.parent / "labdev").resolve()
PY = sys.executable
G = dict(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
CLEAN = {k: v for k, v in os.environ.items() if not k.startswith(("LABDEV_", "GIT_", "PYTHONPATH"))}

tmp = Path(tempfile.mkdtemp(prefix="mmlab-e2e-"))
import pgserver  # noqa: E402

pg = pgserver.get_server(tmp / "pg", cleanup_mode="stop")
(tmp / "central.env").write_text(f"LABDEV_DSN={pg.get_uri()}\n")
ENV = dict(CLEAN, **G, LABDEV_CONFIG=str(tmp / "central.env"), LABDEV_DATA=str(tmp / "data"), LABDEV_AUTO_UPDATE="0",
           LABDEV_USER="e2e", HOME=str(tmp / "home"), PYTHONPATH=str(LABDEV), MPLBACKEND="Agg")
(tmp / "home").mkdir()


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True, env=dict(CLEAN, **G)).stdout.strip()


def labdev(*args, cwd=LABDEV):
    p = subprocess.run([PY, "-P", "-W", "ignore", "-m", "labdev.cli", *map(str, args)], env=ENV, capture_output=True,
                       text=True, timeout=600, cwd=cwd)
    return p.returncode, p.stdout + p.stderr


def snapshot() -> Path:
    """This branch's committed tree as a one-commit repository without a remote."""
    snap = tmp / "multimode_expts"
    snap.mkdir()
    tar = subprocess.run(["git", "archive", "HEAD"], cwd=REPO, check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(snap)], input=tar, check=True)
    git(snap, "init", "-q", "-b", "labdev")
    git(snap, "add", "-A")
    git(snap, "commit", "-qm", f"snapshot of {git(REPO, 'rev-parse', '--short', 'HEAD')}")
    return snap


def main():
    sys.path.insert(0, str(REPO))
    from mmlab import seed
    import yaml
    phys = yaml.safe_load((LABDEV / "devices/bf5sim.yaml").read_text())
    (tmp / "bf5sim.yaml").write_text(json.dumps(seed.setup_doc(physical=phys, sim=True)))
    os.environ.update(ENV)
    sys.path.insert(0, str(LABDEV))
    from labdev import db
    db.init()
    rc, out = labdev("config", "import", "bf5sim", tmp / "bf5sim.yaml")
    assert rc == 0, out
    snap = snapshot()
    eng = subprocess.Popen([PY, "-P", "-W", "ignore", "-m", "labdev.cli", "engine", "bf5sim", "--no-update"], env=ENV,
                           cwd=LABDEV, stdout=open(tmp / "engine.log", "w"), stderr=subprocess.STDOUT)
    try:
        expt = dict(qubits=[0], reps=10, rounds=1, start=0, step=200, expts=21, checkEF=False, checkZZ=False,
                    pulse_type="gauss", sigma_test=0.035, prepulse=False, postpulse=False, gate_based=False,
                    single_shot=False, user_defined_freq=[False, 0], normalize=False)
        rc, out = labdev("submit", "bf5sim", "mmlab.jobs:run", "--wait",
                         "experiment=single_qubit.amplitude_rabi:AmplitudeRabiExperiment", f"expt={json.dumps(expt)}",
                         "analyze=false", cwd=snap)
        print(out)
        c = db.connect()
        run = c.execute("SELECT code, experiment, result, ok, data_path, env FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        assert run is not None, f"no run stored; engine log:\n{(tmp / 'engine.log').read_text()[-3000:]}"
        print("run", run["code"], run["experiment"], "ok", run["ok"], run["result"].get("trust"))
        assert "display failed" not in out, out
        import h5py
        with h5py.File(run["data_path"]) as f:
            print("arrays", {k: f[k].shape for k in f})
            assert f["avgi"].shape == (21,)
        assert run["env"].get("repo_name"), run["env"]
        print("E2E OK: repo", run["env"].get("repo_name"), "library", run["env"].get("core_commit", "")[:10])
    finally:
        eng.terminate()
        eng.wait(timeout=30)
        print("engine log tail:\n" + (tmp / "engine.log").read_text()[-1500:])


if __name__ == "__main__":
    main()
