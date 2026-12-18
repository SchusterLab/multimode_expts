"""Write the real-run fixture of the M1 estimator tests, ``tests/data/m1_fits/runs.json``, from the cache of
``tools/trust_fetch.py m1`` (labdev read only; run that first). Needs no labdev:

    uv run python tools/m1_fixture.py [cache_dir]

Per run: code, family (Chevron, N1Map, ParityRevival, ParityFreq, CavityRamsey, ParityGain, T1ef), node, autocal_ok
(runs.ok), the arrays the estimator reads (signals rounded to 6 significant digits, scan axes to 10), the values autocal stored in its run
record (``stored``: the numbers its decision used) and the config values the step compared with (``config``). The
tests pin the new estimators and autocal's decisions on these runs (``tests/test_m1_fits.py``).
"""
from __future__ import annotations

import datetime
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".trust_cache" / "m1"
FIXTURE = ROOT / "tests" / "data" / "m1_fits" / "runs.json"
# family -> (arrays, stored result keys)
FAMILIES = {
    "Chevron": (("freq_sweep", "xpts", "avgi"), ("best", "lo", "hi")),
    "N1Map": (("x_pts", "y_pts", "success"), ("median", "spread", "old", "change")),
    "ParityRevival": (("xpts", "avgi"), ("pi", "snr", "old", "lo", "hi")),
    "ParityFreq": (("xpts", "avgi"), ("x0", "width", "snr", "old", "lo", "hi")),
    "CavityRamsey": (("xpts", "avgi"), ("freq", "freq_err", "snr", "decay", "delta", "ramsey_freq")),
    "ParityGain": (("xpts", "parity"), ("gain_to_alpha", "rel_err", "alpha_scale", "rms", "offset_free_fit",
                                        "g2a_offset_free", "library_gain_to_alpha", "library_scale")),
    "T1ef": (("wait", "m_I", "m_Q"), ("T1", "T1_err")),
}


AXES = ("freq_sweep", "xpts", "x_pts", "y_pts", "wait")     # scan axes keep 10 digits (frequencies near 2 GHz)


def _round(a, digits=6):
    a = np.asarray(a, float)
    return np.vectorize(lambda v: float(f"{v:.{digits}g}"))(a).tolist() if a.size else []


def _scalar(v):
    try:
        return float(np.ravel(v)[0])
    except (TypeError, ValueError, IndexError):
        return None


def build(cache=CACHE, path=FIXTURE):
    cache = Path(cache)
    runs = []
    for m in json.loads((cache / "runs.json").read_text()):
        fam = m["experiment"]
        if fam not in FAMILIES or m.get("data_mismatch"):
            continue
        keys, stored = FAMILIES[fam]
        with np.load(cache / f"{m['code']}.npz") as z:
            arrays = {k: np.asarray(z[k]) for k in keys}
        if fam == "Chevron":
            arrays["xpts"] = arrays["xpts"][0] if arrays["xpts"].ndim > 1 else arrays["xpts"]
        if fam == "N1Map":
            arrays["success"] = arrays["success"][0]            # one N (N = 1): rows x frequencies
        if fam == "ParityGain":
            arrays["xpts"] = arrays["xpts"][:arrays["parity"].size]     # the first half: the 'minus' gains
        man = m.get("manipulate") or {}
        config = dict(
            gain_to_alpha=_scalar(man.get("gain_to_alpha")), alpha_scale=_scalar(man.get("alpha_scale")),
            revival_time=_scalar(man.get("revival_time")), f_ge=_scalar(man.get("f_ge")),
            T1_ge=_scalar(m.get("qubit_T1")), ramsey_freq=m["expt"].get("ramsey_freq"))
        runs.append(dict(code=m["code"], family=fam, node=m["node"], autocal_ok=m["autocal_ok"],
                         started_at=m["started_at"][:16],
                         arrays={k: _round(v, 10 if k in AXES else 6) for k, v in arrays.items()},
                         stored={k: m["result"].get(k) for k in stored if k in m["result"]},
                         config={k: v for k, v in config.items() if v is not None}))
    out = dict(provenance=dict(source="labdev runs of bf5 (client.sql / client.load, read only) via "
                                      "tools/trust_fetch.py m1", script="tools/m1_fixture.py",
                               created=datetime.date.today().isoformat(),
                               note="arrays as stored; signals rounded to 6 significant digits, scan axes to 10"),
               runs=runs)
    text = json.dumps(out, indent=1)
    text = re.sub(r"\[[^\[\]{}]*\]", lambda mm: re.sub(r"\s+", "", mm.group(0)), text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")
    return path


if __name__ == "__main__":
    print(build(*(sys.argv[1:2] or [CACHE])))
