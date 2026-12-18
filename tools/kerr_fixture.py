"""Read displacement cavity Ramsey runs from labdev, for ``fitting.cavity_kerr.assess_kerr_ramsey``.

A thin adapter: labdev is imported here, never in ``fitting/`` or ``theory/``. It only reads
(``client.sql``, ``client.load``).

    traces, meta = traces_from_runs(["crb4d", "crac7", ...])
    assess_kerr_ramsey(traces, rf=meta["rf_mhz"], gain_to_alpha=meta["gain_to_alpha"])

Run as a script, it writes the test fixture ``tests/data/cavity_kerr/cavity_ramsey_runs.json``
(the M1 Kerr sets at coupler 0.15, 0.45 and 0.40 mA, 2026-12-12/13). It needs the labdev client,
not the uv venv of this repo. PowerShell, from the repo root:

    $env:PYTHONPATH="$HOME\\Code\\qubit-measurement"
    & $HOME\\.venvs\\labdev-mm\\Scripts\\python.exe -P tools\\kerr_fixture.py
"""
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

import numpy as np

SETS = {      # name -> job codes; rf 1.0 MHz in all. The first code of each set is a sign check (drive moved).
    "0.15mA": ["cw7w7", "crb4d", "crac7", "cytx8", "c54g6", "c62yj", "c87nz"],
    "0.45mA": ["c8rt6", "cvq4v", "cc9dh", "c93zn", "c5aat", "crgg9", "c35gp", "c42e8"],
    "0.40mA": ["c4ryg", "c6z2d", "c8dt2", "c2g2g", "c25kw", "cnz5d", "c4eb2"],
}
FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "data" / "cavity_kerr" / "cavity_ramsey_runs.json"


def _run(code):
    from labdev import client
    if not re.fullmatch(r"[a-z0-9]+", code):
        raise ValueError(f"not a job code: {code!r}")
    rows = client.sql("select r.id, r.cfg, r.device, r.experiment from runs r join jobs j on j.id = r.job_id "
                      f"where j.code = '{code}'")
    if len(rows) != 1:
        raise ValueError(f"job {code}: {len(rows)} runs, expected 1")
    row = rows[0]
    d = client.load(row["id"])
    expt = row["cfg"]["expt"]
    hw = row["device"]["mm"]["hardware"]
    return dict(code=code, run_id=int(row["id"]), experiment=row["experiment"],
                t_us=np.asarray(d["xpts"], float), avgi=np.asarray(d["avgi"], float),
                gain=float(expt["disp_gain"]), drive_mhz=float(expt["disp_freq"]), rf_mhz=float(expt["ramsey_freq"]),
                reps=int(expt["reps"]), rounds=int(expt["rounds"]),
                gain_to_alpha=float(hw["device"]["manipulate"]["gain_to_alpha"][0]),
                coupler_current_a=float(hw["hw"]["yoko_coupler"]["current"]))


def traces_from_runs(job_codes):
    """-> (traces, meta). traces: list of (t_us, avgi, gain, drive_freq_MHz), one per job, in the given order.
    meta: rf_mhz and gain_to_alpha (from the runs' config; they must agree across the runs), and per run the
    code, run id, reps, rounds and coupler current."""
    runs = [_run(c) for c in job_codes]
    for key in ("rf_mhz", "gain_to_alpha"):
        vals = {r[key] for r in runs}
        if len(vals) != 1:
            raise ValueError(f"{key} differs between the runs: {sorted(vals)}")
    traces = [(r["t_us"], r["avgi"], r["gain"], r["drive_mhz"]) for r in runs]
    meta = dict(rf_mhz=runs[0]["rf_mhz"], gain_to_alpha=runs[0]["gain_to_alpha"],
                runs=[{k: r[k] for k in ("code", "run_id", "experiment", "reps", "rounds", "coupler_current_a")}
                      for r in runs])
    return traces, meta


def build_fixture(path=FIXTURE):
    out = dict(provenance=dict(
        source="labdev runs (client.sql / client.load), read only; y = avgi (ADC units), t = xpts (us)",
        script="tools/kerr_fixture.py", created=datetime.date.today().isoformat(),
        note="gain_to_alpha is the config value in each run (manipulate.gain_to_alpha[0])"), sets={})
    for name, codes in SETS.items():
        traces, meta = traces_from_runs(codes)
        out["sets"][name] = dict(
            rf_mhz=meta["rf_mhz"], gain_to_alpha=meta["gain_to_alpha"], runs=meta["runs"],
            traces=[dict(code=c, gain=g, drive_mhz=fd, t_us=t.tolist(), y=y.tolist())
                    for c, (t, y, g, fd) in zip(codes, traces)])
    text = json.dumps(out, indent=1)
    # one line per array: readable metadata, small file
    text = re.sub(r"\[[^\[\]{}]*\]", lambda m: re.sub(r"\s+", "", m.group(0)), text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")
    return path


if __name__ == "__main__":
    print(build_fixture())
