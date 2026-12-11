"""End to end: one autocal ladder through labdev's real engine on bf5sim (see e2e_labdev.py for the setup: a private
Postgres, the pinned calibration as values, `labdev engine bf5sim` as a process).

Submits `mmlab.autocal:autocal ladder=readout` (mock zeros: the resonator scan passes, being report-only; the single shot
cannot calibrate and stops the ladder) and checks the store: two runs for the one job, `autocal.readout.res_spec` ok
and `autocal.readout.single_shot` not ok, the job done but not ok with the stop as its error.

The snapshot is this checkout's working tree (tracked and untracked files, not the ignored ones), so it runs before a
commit; e2e_labdev.py snapshots HEAD.

    PYTHONPATH=. python tests/labdev/e2e_labdev_autocal.py ../labdev

Not collected by pytest.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from tests.labdev import e2e_labdev as E   # starts the private Postgres (module level)


def snapshot_worktree():
    snap = E.tmp / "multimode_expts"
    snap.mkdir()
    files = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=E.REPO,
                           check=True, capture_output=True).stdout
    files = b"\0".join(f for f in files.split(b"\0") if f and (E.REPO / f.decode()).is_file())
    tar = subprocess.run(["tar", "-c", "--null", "-T", "-"], cwd=E.REPO, input=files, check=True,
                         capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(snap)], input=tar, check=True)
    E.git(snap, "init", "-q", "-b", "labdev")
    E.git(snap, "add", "-A")
    E.git(snap, "commit", "-qm", "working tree snapshot")
    return snap


def main():
    sys.path.insert(0, str(E.REPO))
    from mmlab import seed
    import yaml
    phys = yaml.safe_load((E.LABDEV / "devices/bf5sim.yaml").read_text())
    (E.tmp / "bf5sim.yaml").write_text(json.dumps(seed.setup_doc(physical=phys, sim=True)))
    os.environ.update(E.ENV)
    sys.path.insert(0, str(E.LABDEV))
    from labdev import db
    db.init()
    rc, out = E.labdev("config", "import", "bf5sim", E.tmp / "bf5sim.yaml")
    assert rc == 0, out
    snap = snapshot_worktree()
    eng = subprocess.Popen([E.PY, "-P", "-W", "ignore", "-m", "labdev.cli", "engine", "bf5sim", "--no-update"], env=E.ENV,
                           cwd=E.LABDEV, stdout=open(E.tmp / "engine.log", "w"), stderr=subprocess.STDOUT)
    try:
        rc, out = E.labdev("submit", "bf5sim", "mmlab.autocal:autocal", "--wait", "ladder=readout",
                           'overrides={"*": {"reps": 10}}', cwd=snap)
        print(out)
        c = db.connect()
        job = c.execute("SELECT id, status, ok, error FROM jobs ORDER BY id DESC LIMIT 1").fetchone()
        assert job is not None, f"no job; engine log:\n{(E.tmp / 'engine.log').read_text()[-3000:]}"
        runs = c.execute("SELECT code, experiment, ok, result, figure IS NOT NULL AS fig FROM runs WHERE job_id=%s ORDER BY id",
                         (job["id"],)).fetchall()
        for r in runs:
            print("run", r["code"], r["experiment"], "ok", r["ok"], r["result"].get("reason", ""))
        assert job["status"] == "done" and job["ok"] is False, dict(job)
        assert "stopped at readout.single_shot" in (job["error"] or ""), dict(job)
        assert [r["experiment"] for r in runs] == ["autocal.readout.res_spec", "autocal.readout.single_shot"], runs
        assert [r["ok"] for r in runs] == [True, False] and runs[0]["fig"]
        print("E2E AUTOCAL OK: job", job["id"], "runs", [r["code"] for r in runs])
    finally:
        eng.terminate()
        eng.wait(timeout=30)
        print("engine log tail:\n" + (E.tmp / "engine.log").read_text()[-1500:])


if __name__ == "__main__":
    main()
