"""Write the real-run fixtures of the storage estimator tests from the cache of ``tools/trust_fetch.py storage``
(labdev read only; run that first). Needs no labdev:

    uv run python tools/storage_fixture.py [cache_dir] [pins.json]

``tests/data/storage_fits/runs.json.gz``: every stored autocal run of the storage, storage_rabi, Floquet and acceptance
phases of bf5 (12-11 to 12-14; branches flux-0.15mA, main, flux-0.45mA, flux-0.40mA). Per run: code, node, family,
branch, autocal_ok (runs.ok), the arrays the estimator reads (signals rounded to 6 significant digits, scan axes to
10), the readout levels (Ig, Ie), the expt values the step used, the values autocal stored in its run record
(``stored``) and the row of the swap tables at the run's start (``config``: what the step compared with). With
pins.json (the output of ``docs/log/2026-12-18_storage-fits/storage_equivalence.py`` on a ``git archive`` of labdev
693ae77) each run also gets ``pinned``: that code's decision (ok, value of the first change, recentre), which
``tests/test_storage_fits.py`` pins.

``tests/data/storage_fits/tables.json``: per branch the storage and Floquet swap tables at the first and the last
stored run, M1 f_ge and the coupler current, and the calibrated values (the swap frequency of every passed
``ea_freq_fine2`` step and the gain, pi of that table), for the seed-rule tests (``tests/test_storage_seeds.py``).
"""
from __future__ import annotations

import csv
import datetime
import gzip
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".trust_cache" / "storage"
OUT = ROOT / "tests" / "data" / "storage_fits"
AXES = ("freq_sweep", "xpts", "x_pts", "N_pts", "ypts", "time_us")
# family -> arrays
FAMILIES = {
    "Spec": ("xpts", "avgi"),
    "Chevron": ("freq_sweep", "xpts", "avgi"),
    "SwapRabi": ("xpts", "avgi"),
    "SwapEA": ("x_pts", "N_pts", "avgi", "prod_avgi"),
    "FloquetEA": ("x_pts", "N_pts", "avgi", "prod_avgi"),
    "StarkPhase": ("xpts", "ypts", "avgi", "prod_avgi"),
    "ReadoutConfusion": ("multiparity_confusion_matrices", "calibration_shot_counts"),
    "Walk": ("xpts", "time_us", "n_mean_corrected"),
    "Converged": (),
}
EXPT_KEYS = ("start", "step", "expts", "span", "parameter_to_test", "n_pulses", "n_step", "n_start", "gain", "freq",
             "pulse_type", "stor_mode_no", "stor_A", "stor_B", "n_pulses", "length", "flux_drive", "reps",
             "occupations", "swap_stors", "ro_stors")


def family(node: str) -> str:
    k = node.split(".")[-1]
    if node.startswith("autocal.acceptance."):
        return "ReadoutConfusion" if k == "readout_calibration" else "Walk"
    if node.startswith("autocal.floquet."):
        return "StarkPhase" if ".phase_" in node else "FloquetEA"
    return {"spec": "Spec", "chevron": "Chevron", "len_rabi": "SwapRabi", "converged": "Converged"}.get(k, "SwapEA")


def _round(a, digits=6):
    a = np.asarray(a, float)
    return np.vectorize(lambda v: float(f"{v:.{digits}g}"))(a).tolist() if a.size else []


def _table(text):
    return {r["stor_name"]: r for r in csv.DictReader(io.StringIO(text or ""))}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _row(m):
    """The storage / Floquet row of the run's mode at its start (what the step compares with)."""
    st, fl = _table(m.get("storage_swap_csv")), _table(m.get("floquet_swap_csv"))
    out = {}
    mm = re.search(r"M1-S(\d)", m["node"])
    if mm:
        name = f"M1-S{mm.group(1)}"
        s, f = st.get(name, {}), fl.get(name, {})
        out.update(row=name, freq=_num(s.get("freq (MHz)")), gain=_num(s.get("gain (DAC units)")),
                   pi=_num(s.get("pi (mus)")), fl_freq=_num(f.get("freq (MHz)")), fl_gain=_num(f.get("gain (DAC units)")),
                   fl_pi_frac=_num(f.get("pi_frac")))
    ab = re.search(r"S(\d)<-S(\d)", m["node"])
    if ab:
        a, b = ab.groups()
        out.update(phase_from=_num(fl.get(f"M1-S{a}", {}).get(f"phase_from_M1-S{b} (deg)")))
    return out


def _levels(readout):
    try:
        return [float(np.ravel(readout["Ig"])[0]), float(np.ravel(readout["Ie"])[0])]
    except (KeyError, TypeError, IndexError, ValueError):
        return None


def build_runs(meta, cache):
    runs = []
    for m in meta:
        if m.get("data_mismatch"):
            continue
        fam = family(m["node"])
        with np.load(cache / f"{m['code']}.npz") as z:
            arrays = {k: np.asarray(z[k]) for k in FAMILIES[fam] if k in z.files}
        if fam == "Chevron" and arrays["xpts"].ndim > 1:
            arrays["xpts"] = arrays["xpts"][0]
        info = (m.get("result_full") or {}).get("info", {}) or {}
        stored = {k: v for k, v in info.items() if isinstance(v, (int, float, str, bool, list)) and k != "rates"
                  and not (isinstance(v, list) and len(v) > 40)}
        changes = [dict(label=c.get("label"), old=c.get("old"), new=c.get("new"))
                   for c in (m.get("result_full") or {}).get("changes", [])]
        runs.append(dict(code=m["code"], node=m["node"], family=fam, branch=m.get("branch"),
                         autocal_ok=m["autocal_ok"], started_at=m["started_at"][:16], levels=_levels(m["readout"]),
                         expt={k: m["expt"][k] for k in EXPT_KEYS if k in (m.get("expt") or {})},
                         arrays={k: _round(v, 10 if k in AXES else 6) for k, v in arrays.items()},
                         stored=stored, changes=changes, config=_row(m)))
    return runs


def build_tables(meta):
    out = {}
    for br in sorted({m.get("branch") for m in meta}):
        ms = [m for m in meta if m.get("branch") == br]
        first, last = ms[0], ms[-1]

        def tab(m):
            st, fl = _table(m["storage_swap_csv"]), _table(m["floquet_swap_csv"])
            rows = {k: dict(freq=_num(v.get("freq (MHz)")), gain=_num(v.get("gain (DAC units)")), pi=_num(v.get("pi (mus)")))
                    for k, v in st.items() if re.fullmatch(r"M[12]-S\d|M1|M2", k)}
            flo = {k: dict(freq=_num(v.get("freq (MHz)")), gain=_num(v.get("gain (DAC units)")), length=_num(v.get("len (mus)")),
                           ramp_sigma=_num(v.get("ramp_sigma (mus)")), pi_frac=_num(v.get("pi_frac")))
                   for k, v in fl.items()}
            return dict(code=m["code"], started_at=m["started_at"][:16], storage=rows, floquet=flo)
        cal = {}
        for m in ms:
            if m["node"].endswith("ea_freq_fine2") and m["autocal_ok"]:
                row = re.search(r"M1-S\d", m["node"]).group()
                new = [c["new"] for c in (m["result_full"] or {}).get("changes", [])]
                if new:
                    cal[row] = dict(freq=float(new[0]), code=m["code"])
        weak = []
        for m in ms:
            info = (m.get("result_full") or {}).get("info", {}) or {}
            if m["node"].endswith(".spec") and m["autocal_ok"] and "weak_line" in info:
                weak.append(dict(row=re.search(r"M1-S\d", m["node"]).group(), code=m["code"], gain=m["expt"].get("gain"),
                                 weak=float(info["weak_line"])))
        f_ge = first.get("m1_f_ge")
        out[br] = dict(coupler_A=first.get("coupler_A"), m1_f_ge=float(np.ravel(f_ge)[0]) if f_ge else None,
                       first=tab(first), last=tab(last), calibrated=cal, spec_lines=weak)
    return out


def build(cache=CACHE, pins=None, out=OUT):
    cache = Path(cache)
    meta = json.loads((cache / "runs.json").read_text())
    pinned = json.loads(Path(pins).read_text()) if pins else {}
    prov = dict(source="labdev runs of bf5 (client.sql / client.load, read only) via tools/trust_fetch.py storage",
                script="tools/storage_fixture.py", created=datetime.date.today().isoformat(),
                note="arrays as stored; signals rounded to 6 significant digits, scan axes to 10")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs = build_runs(meta, cache)
    for r in runs:
        p = pinned.get(r["code"])
        if p and "error" not in p:
            r["pinned"] = dict(ok=p["ok"], value=p["value"], recentre=p["recentre"], reason=p["reason"])
    with gzip.open(out / "runs.json.gz", "wt", encoding="utf-8") as f:
        json.dump(dict(provenance=prov, runs=runs), f, separators=(",", ":"))
    (out / "tables.json").write_text(json.dumps(dict(provenance=prov, branches=build_tables(meta)), indent=1) + "\n")
    return out


if __name__ == "__main__":
    print(build(*(sys.argv[1:3] or [CACHE])))
