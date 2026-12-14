"""Write the real-run fixture of the trust-rule tests, ``tests/data/trust_rules/runs.json``, from the cache of
``tools/trust_fetch.py`` (labdev read only; run that first). Needs no labdev:

    uv run python tools/trust_fixture.py [cache_dir]
    uv run python tools/trust_fixture.py autocal [cache_dir]     # tests/data/trust_rules/autocal_runs.json

Per run: the run code, experiment, start time, the expt values the estimator uses (ramsey_freq, echoes, readout,
fock), for a length Rabi the readout levels (Ig, Ie) of the run, and the arrays it reads (rounded to 6 significant
digits): xpts and avgi (amps for the resonator); for a histogram the rotated shots Ig_rot, Qg_rot, Ie_rot, Qe_rot of two runs only (they are large). Runs whose data file
does not match their labdev datasets record are left out. The tests pin the verdicts and key values of
``tools/trust_replay.estimate`` on these arrays.
"""
from __future__ import annotations

import datetime
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trust_replay import readout_levels  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".trust_cache"
FIXTURE = ROOT / "tests" / "data" / "trust_rules" / "runs.json"
AUTOCAL_FIXTURE = ROOT / "tests" / "data" / "trust_rules" / "autocal_runs.json"
# the autocal runs of tests/test_trust_autocal.py: every run where the verdicts differed on 2026-12-14, the two storage
# spectra a glitch point misled before the multistart, the narrow-line spectrum c9ced, one ladder Ramsey (0.72 periods),
# two f0-g1 / f1-g2 length Rabis (the two mmlab LengthRabiGeneralF0g1 runs lost their data file)
AUTOCAL_CODES = ("cy5qj.4", "c7xwr", "c7xwr.2", "c4894", "c4cxy", "cmfj3", "cv4th", "ch9vv.2", "cty3y.2", "cgr6j",
                 "c9ced", "c6azd.2", "c6azd.13", "c3tf8.8",
                 # 0.40 mA runs judged by eye in the device session (12-14): good, bad, spec retry
                 "c4894.2", "c4894.4", "ckt6s", "ccc63", "c554t", "cc75h", "cf5hb", "cr9wd", "c8bht",
                 "cbj9d")   # an earlier M1-S1 swap of 0.35 depth that only the depth check rejects
HISTOGRAMS = ("c9nqv", "cw4cb")          # the lowest and the highest fidelity of the clean histograms
RULED = ("Histogram", "AmplitudeRabi", "Ramsey", "CavityModeRamsey", "T1", "CavityModeT1", "ResonatorSpectroscopy",
         "PulseProbeSpectroscopy", "PulseProbeF0g1Spectroscopy", "CavityDisplacementRamsey", "LengthRabiGeneralF0g1")
EXPT_KEYS = ("ramsey_freq", "echoes", "readout", "fock", "sweep", "mode", "storage_mode_idx", "disp_gain")


def _round(a):
    return [float(f"{v:.6g}") for v in np.asarray(a, float).ravel()]


def build(cache=CACHE, path=FIXTURE, codes=None):
    """codes: keep only these runs (the autocal fixture); None: every clean run, histograms only HISTOGRAMS."""
    cache = Path(cache)
    meta = json.loads((cache / "runs.json").read_text())
    runs = []
    for m in meta:
        if m.get("data_mismatch"):
            continue
        ex = m["experiment"]
        if ex not in RULED:      # a family in an older cache that has no rule now
            continue
        if codes is not None and m["code"] not in codes:
            continue
        if codes is None and ex == "Histogram" and m["code"] not in HISTOGRAMS:
            continue
        with np.load(cache / f"{m['code']}.npz") as z:
            if ex == "Histogram":
                arrays = {k: _round(z[k]) for k in ("Ig_rot", "Qg_rot", "Ie_rot", "Qe_rot")}
            else:
                keys = ("xpts", "amps") if ex == "ResonatorSpectroscopy" else ("xpts", "avgi")
                arrays = {k: _round(z[k]) for k in keys}
        run = dict(code=m["code"], experiment=ex, started_at=m["started_at"][:16],
                   expt={k: m["expt"][k] for k in EXPT_KEYS if k in m["expt"]}, arrays=arrays)
        levels = readout_levels(m.get("readout"))
        if ex == "LengthRabiGeneralF0g1" and levels:
            run.update(levels=list(levels))
        if "node" in m:
            run.update(node=m["node"], autocal_ok=m["autocal_ok"])
        runs.append(run)
    out = dict(provenance=dict(source="labdev runs of bf5 (client.sql / client.load, read only) via tools/trust_fetch.py",
                               script="tools/trust_fixture.py", created=datetime.date.today().isoformat(),
                               note="arrays as stored by mmlab.jobs.run; values rounded to 6 significant digits"),
               runs=runs)
    text = json.dumps(out, indent=1)
    text = re.sub(r"\[[^\[\]{}]*\]", lambda mm: re.sub(r"\s+", "", mm.group(0)), text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")
    return path


if __name__ == "__main__":
    if sys.argv[1:2] == ["autocal"]:      # uv run python tools/trust_fixture.py autocal [cache_dir]
        print(build(*(sys.argv[2:3] or [CACHE / "autocal"]), path=AUTOCAL_FIXTURE, codes=AUTOCAL_CODES))
    else:
        print(build(*(sys.argv[1:2] or [CACHE])))
