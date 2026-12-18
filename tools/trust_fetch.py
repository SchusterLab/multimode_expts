"""Copy the stored bf5 runs of the experiments with a trust rule from labdev into a local cache, for
``tools/trust_replay.py``.

Read only: ``client.sql`` (SELECT) and ``client.load``; nothing is written to labdev. labdev is imported here and in no
module under ``fitting/`` or ``experiments/``. It needs the labdev client, not the uv venv of this repo. PowerShell,
from the repo root:

    $env:PYTHONPATH="$HOME\\Code\\qubit-measurement"
    & $HOME\\.venvs\\labdev-mm\\Scripts\\python.exe -P tools\\trust_fetch.py [cache_dir]
    & $HOME\\.venvs\\labdev-mm\\Scripts\\python.exe -P tools\\trust_fetch.py autocal [cache_dir]   # the autocal runs
    & $HOME\\.venvs\\labdev-mm\\Scripts\\python.exe -P tools\\trust_fetch.py m1 [cache_dir]        # M1 runs, ef T1 runs
    & $HOME\\.venvs\\labdev-mm\\Scripts\\python.exe -P tools\\trust_fetch.py storage [cache_dir]   # storage, Floquet, acceptance

The cache (default ``.trust_cache/``, not in git): one ``<run code>.npz`` per run (its arrays) and ``runs.json`` (per run:
run code, job code (a job can store several runs), run id, experiment, start time, the expt config, the stored result scalars and the readout/qubit config values
the replay uses).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXPERIMENTS = ("Histogram", "AmplitudeRabi", "Ramsey", "CavityModeRamsey", "T1", "CavityModeT1",
               "ResonatorSpectroscopy", "PulseProbeSpectroscopy", "PulseProbeF0g1Spectroscopy",
               "CavityDisplacementRamsey", "LengthRabiGeneralF0g1", "CavityRamsey", "ParityDelay", "ParityFreq",
               "ParityGain", "T1Cavity")
DEFAULT = Path(__file__).resolve().parent.parent / ".trust_cache"


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def data_mismatch(datasets: dict, arrays: dict) -> str:
    """'' when the loaded arrays have the names and shapes of the run's ``datasets`` record, else what differs.
    (Found 2026-12-13: some runs of 12-11, data files ``shipped/run_00000NN.h5``, load the arrays of another run.)"""
    want = {k: tuple(v.get("shape") or ()) for k, v in datasets.items() if not k.startswith("_")}
    have = {k: tuple(np.shape(v)) for k, v in arrays.items()}
    if not want:
        return ""
    if set(want) != set(have):
        return f"datasets record {sorted(want)[:4]}..., file {sorted(have)[:4]}..."
    bad = [k for k in want if want[k] != have[k]]
    return f"shapes differ: {bad[:3]}" if bad else ""


COLS = ("r.id, r.code, j.code as job, r.experiment, r.started_at, r.cfg, r.result, r.device, r.datasets, r.data_path, "
        "r.ok")

# autocal node (regex on runs.experiment) -> the Experiment family whose estimator answers the same question
AUTOCAL = (
    (r"^autocal\.(readout\.single_shot|qubit\.single_shot_final|manipulate\.single_shot_ar)$", "Histogram"),
    (r"^autocal\.readout\.res_spec$", "ResonatorSpectroscopy"),
    (r"^autocal\.(qubit\.(ge|ef)_spec|ladder\.[a-z0-9-]+\.qspec|storage\.M1-S\d\.spec|manipulate\.parity_freq)$",
     "PulseProbeSpectroscopy"),
    (r"^autocal\.(qubit\.(ge|ef)_amprabi|ladder\.[a-z0-9-]+\.amprabi)$", "AmplitudeRabi"),
    (r"^autocal\.(qubit\.(ge|ef)_ramsey(_fine)?|ladder\.[a-z0-9-]+\.ramsey|manipulate\.cavity_ramsey)$", "Ramsey"),
    (r"^autocal\.qubit\.t1_(ge|ef)$", "T1"),
    (r"^autocal\.ladder\.[a-z0-9-]+\.lenrabi(_final)?$", "LengthRabiGeneralF0g1"),
    # storage swap length Rabi (SidebandGeneralExperiment): the same swap Rabi physics, judged by fit_length_rabi
    (r"^autocal\.storage(_rabi)?\.M1-S\d\.len_rabi$", "LengthRabiGeneralF0g1"),
)


def autocal_family(node: str):
    import re
    return next((fam for pat, fam in AUTOCAL if re.match(pat, node)), None)


def _store(client, row, cache, experiment, drop=()):
    d = client.load(row["id"])
    arrays = {k: np.asarray(v) for k, v in d.items() if not k.startswith("_") and k not in drop}
    np.savez_compressed(cache / f"{row['code']}.npz", **arrays)
    mismatch = data_mismatch({k: v for k, v in (row.get("datasets") or {}).items() if k not in drop}, arrays)
    device = row.get("device") or {}
    dev = (device.get("mm") or {}).get("hardware", {}).get("device", {})
    native_q = ((device.get("targets") or {}).get("q") or {})       # a native config (mmlab-native-1): q:qubit.*, q:readout.*
    print(row["code"], row["experiment"], sorted(arrays)[:6], mismatch or "")
    return dict(code=row["code"], job=row["job"], run_id=int(row["id"]), experiment=experiment,
                started_at=str(row["started_at"]), data_path=row.get("data_path"),
                data_mismatch=mismatch, expt=_plain((row["cfg"] or {}).get("expt", {})),
                params=_plain((row["cfg"] or {}).get("params", {})),
                result={k: v for k, v in (row["result"] or {}).items() if isinstance(v, (int, float, str))},
                readout=_plain(native_q.get("readout") or dev.get("readout", {})),
                qubit_f_ge=_plain(dev.get("qubit", {}).get("f_ge")),
                qubit_T1=_plain((native_q.get("qubit") or {}).get("T1", (dev.get("qubit") or {}).get("T1"))),
                manipulate=_plain({k: dev.get("manipulate", {}).get(k)
                                   for k in ("gain_to_alpha", "alpha_scale", "kerr", "f_ge", "revival_time",
                                             "revival_time_fast")}))


def fetch(cache=DEFAULT):
    from labdev import client
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    names = ", ".join(f"'{e}'" for e in EXPERIMENTS)
    rows = client.sql(f"select {COLS} from runs r join jobs j on j.id = r.job_id "
                      f"where r.setup = 'bf5' and j.entry = 'mmlab.jobs:run' and r.experiment in ({names}) "
                      "order by r.id")
    meta = [_store(client, row, cache, row["experiment"]) for row in rows]
    (cache / "runs.json").write_text(json.dumps(meta, indent=1))
    return cache


def fetch_autocal(cache=DEFAULT / "autocal"):
    """The autocal runs (job entry mmlab.autocal:autocal) of the nodes in AUTOCAL, for tools/trust_autocal.py. Per run
    also: node (runs.experiment) and autocal_ok (runs.ok, autocal's own verdict); experiment is the mapped family."""
    from labdev import client
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows = client.sql(f"select {COLS} from runs r join jobs j on j.id = r.job_id "
                      "where r.setup = 'bf5' and j.entry = 'mmlab.autocal:autocal' and r.experiment like 'autocal.%' "
                      "order by r.id")
    meta = []
    for row in rows:
        fam = autocal_family(row["experiment"])
        if fam is None:
            continue
        m = _store(client, row, cache, fam)
        m.update(node=row["experiment"], autocal_ok=bool(row["ok"]))
        meta.append(m)
    (cache / "runs.json").write_text(json.dumps(meta, indent=1))
    return cache


# M1 (phase 2): autocal node (regex) -> family of the M1 estimator that answers it (tools/m1_fixture.py)
M1 = (
    (r"^autocal\.ladder\.f\d-g\d\.chevron$", "Chevron"),
    (r"^autocal\.ladder\.f\d-g\d\.n1_map$", "N1Map"),
    (r"^autocal\.ladder\.f\d-g\d\.lenrabi(_final)?$", "LengthRabiGeneralF0g1"),
    (r"^autocal\.manipulate\.revival_time$", "ParityRevival"),
    (r"^autocal\.manipulate\.parity_freq$", "ParityFreq"),
    (r"^autocal\.manipulate\.cavity_ramsey$", "CavityRamsey"),
    (r"^autocal\.manipulate\.gain_to_alpha$", "ParityGain"),
)
# the ef T1 runs of 12-17 (stream D: one exponential gives 55-252 us depending on the readout axis)
T1_EF = ("c3ay2.11", "c76xj.11", "c6by4", "c2jw2")


def fetch_m1(cache=DEFAULT / "m1"):
    """The M1 autocal runs of the nodes in M1 and the ef T1 runs T1_EF, for tools/m1_fixture.py. Per autocal run also
    node and autocal_ok (runs.ok); experiment is the family (T1ef for the T1_EF runs)."""
    import re
    from labdev import client
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows = client.sql(f"select {COLS} from runs r join jobs j on j.id = r.job_id "
                      "where r.setup = 'bf5' and j.entry = 'mmlab.autocal:autocal' and r.experiment like 'autocal.%' "
                      "order by r.id")
    meta = []
    for row in rows:
        fam = next((f for pat, f in M1 if re.match(pat, row["experiment"])), None)
        if fam is None:
            continue
        m = _store(client, row, cache, fam)
        m.update(node=row["experiment"], autocal_ok=bool(row["ok"]))
        meta.append(m)
    codes = ", ".join(f"'{c}'" for c in T1_EF)
    for row in client.sql(f"select {COLS} from runs r join jobs j on j.id = r.job_id where r.code in ({codes}) "
                          "order by r.id"):
        m = _store(client, row, cache, "T1ef")
        m.update(node=row["experiment"], autocal_ok=bool(row["ok"]))
        meta.append(m)
    (cache / "runs.json").write_text(json.dumps(meta, indent=1))
    return cache


# phase 3 (storage): every stored autocal run of the storage, storage_rabi, Floquet and acceptance phases
STORAGE_NODES = r"^autocal\.(storage|storage_rabi|floquet|acceptance)\."


def fetch_storage(cache=DEFAULT / "storage"):
    """The storage, Floquet and acceptance autocal runs, for tools/storage_fixture.py. Per run also: node, autocal_ok
    (runs.ok), branch (the job's config_ref), the coupler current, M1 f_ge and the two swap tables of the run's config
    (storage_swap_csv, floquet_swap_csv: the seed rules read them). The per-shot arrays (idata, qdata) are left out."""
    import re
    from labdev import client
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows = client.sql(f"select {COLS}, j.config_ref as branch from runs r join jobs j on j.id = r.job_id "
                      "where r.setup = 'bf5' and j.entry = 'mmlab.autocal:autocal' and r.experiment like 'autocal.%' "
                      "order by r.id")
    meta = []
    for row in rows:
        if not re.match(STORAGE_NODES, row["experiment"]):
            continue
        m = _store(client, row, cache, "Storage", drop=("idata", "qdata"))
        mm = (row.get("device") or {}).get("mm") or {}
        dev = (mm.get("hardware") or {}).get("device") or {}
        m.update(node=row["experiment"], autocal_ok=bool(row["ok"]), branch=row.get("branch"),
                 coupler_A=_plain(((row.get("device") or {}).get("hw") or {}).get("yoko_coupler", {}).get("current")),
                 m1_f_ge=_plain((dev.get("manipulate") or {}).get("f_ge")),
                 storage_swap_csv=mm.get("storage_swap_csv"), floquet_swap_csv=mm.get("floquet_swap_csv"),
                 result_full=_plain(row.get("result") or {}))
        meta.append(m)
    (cache / "runs.json").write_text(json.dumps(meta, indent=1))
    return cache


if __name__ == "__main__":
    if sys.argv[1:2] == ["autocal"]:
        print(fetch_autocal(*sys.argv[2:3]))
    elif sys.argv[1:2] == ["storage"]:
        print(fetch_storage(*sys.argv[2:3]))
    elif sys.argv[1:2] == ["m1"]:
        print(fetch_m1(*sys.argv[2:3]))
    else:
        print(fetch(sys.argv[1] if len(sys.argv) > 1 else DEFAULT))
