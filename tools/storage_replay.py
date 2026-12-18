"""Replay the storage, Floquet and acceptance node estimators (mmlab/calib/storage.py, floquet.py, acceptance.py) on a
stored autocal run of ``tests/data/storage_fits/runs.json.gz`` (``tools/storage_fixture.py``): the run's arrays as a
core ``Data`` (I + 0j; the readout levels of the run), the node's estimator and check.

``evaluate(run) -> dict(ok, value, recentre, reason, how, keys)`` or None for a step the graph no longer has (the
wide frequency scan of the pre-12-13 storage graph, ``ea_freq_wide``). value is what the node would write first (or
the new window centre when it moves the window). Used by ``tests/test_storage_fits.py`` (the pins: the decisions of
labdev 693ae77, ``pinned`` in the fixture; the old autocal steps were replaced by these nodes on 12-18). No labdev.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from fitting.storage import check_swap_converged
from mmlab.calib import acceptance as A
from mmlab.calib import floquet as F
from mmlab.calib import storage as S
from mmlab.core.node import Verdict, first, within
from mmlab.core.run import Data
from theory.storage_seeds import swap_seed_from_spec


def _data(x: dict, z) -> Data:
    return Data(x=x, units={}, z=dict(m=np.asarray(z, float) + 0j), shots={}, reads=["m"], report={})


def _out(r, value=None, recentre=False, ok=None):
    v = Verdict.of(r) if ok is None else ok
    ok_ = v.ok if isinstance(v, Verdict) else bool(v)
    return dict(ok=bool(ok_), value=None if value is None else float(value), recentre=bool(recentre),
                reason=str(r.get("reason", "")) if not ok_ else "", how=r.get("how", ""),
                keys={k: r[k] for k in ("f0", "pi_length", "value", "m1_rms", "spread", "m1_min", "min_diagonal") if k in r})


def evaluate(run):
    node, cfg, ex = run["node"][len("autocal."):], run["config"], run["expt"]
    a = {k: np.asarray(v, float) for k, v in run["arrays"].items()}
    ig, ie = (float(v) for v in run["levels"])
    fam = run["family"]
    if fam == "Spec":
        r = S.fit_spec_node(_data(dict(freq=a["xpts"]), a["avgi"]))
        v = first(Verdict.of(r), within("weak_line", cfg["freq"], r.get("f0"), max_abs=6.0))
        new = None
        if v.ok:
            n, _ = swap_seed_from_spec(r["f0"], cfg["freq"], keep=S.SPEC_KEEP)
            new = n if n != cfg["freq"] else None
        return _out(r, new, ok=v)
    if fam == "Chevron":
        r = S.fit_chevron_node(ig, ie)(_data(dict(freq=a["freq_sweep"], length=a["xpts"]), a["avgi"]))
        if r["ok"]:
            return _out(r, r["f0"])
        nxt = r.get("next_center", np.nan)
        move = r.get("reason_code") == "edge" and np.isfinite(nxt)       # the runner's recentre rule acts on EDGE only
        return _out(r, nxt if move else None, recentre=bool(move))
    if fam == "SwapRabi":
        r = S.fit_lenrabi_node(ig, ie)(_data(dict(length=a["xpts"]), a["avgi"]))
        return _out(r, r.get("pi_length") if r["ok"] else None)
    if fam == "SwapEA":
        step = node.split(".")[-1]
        if step == "ea_freq_wide":
            return None
        par = "frequency" if "freq" in step else "gain"
        r = S.fit_swap_ea_node(ig, ie, par, fine="fine" in step and par == "frequency", baseline=step == "ea_gain")(
            _data(dict(x=a["x_pts"]), a["avgi"]))
        val = r.get("value")
        if par == "gain" and val is not None and np.isfinite(val):
            val = int(round(val))
        return _out(r, val if (r["ok"] or r.get("recentre")) else None, recentre=r.get("recentre", False))
    if fam == "Converged":
        s = run["stored"]
        why = check_swap_converged([tuple(g) for g in s.get("gains", [])], [tuple(f) for f in s.get("freqs", [])])
        return dict(ok=not why, value=None, recentre=False, reason=str(why), how="", keys={})
    if fam == "FloquetEA":
        r = F.fit_floquet_ea_node(ig, ie)(_data(dict(x=a["x_pts"]), a["avgi"]))
        val = r.get("value")
        if "gain" in node and val is not None and np.isfinite(val):
            val = int(round(val))
        return _out(r, val, recentre=r.get("recentre", False))
    if fam == "StarkPhase":
        which = "coarse" if "phase_coarse" in node else "fine"
        r = F.fit_stark_node(ig, ie, which)(_data(dict(advance=a["xpts"]), a["avgi"]))
        return _out(r, r.get("phase_from"), recentre=r.get("recentre", False))
    if fam == "ReadoutConfusion":
        modes = list(ex.get("ro_stors", [0, 4, 5, 6, 7]))
        e = SimpleNamespace(data=dict(multiparity_confusion_matrices=a["multiparity_confusion_matrices"]),
                            analyze=lambda data=None: None)
        return _out(A.fit_calibration_node(modes)(Data({}, {}, {}, {}, [], dict(expt=e, station=None))))
    if fam == "Walk":
        s = run["stored"]
        stors = list(ex.get("swap_stors", [4, 5, 6, 7]))
        hw = SimpleNamespace(floquet_cycle_us=s["cycle_us"], couplings_MHz=[s["coupling_kHz"] / 1e3] * len(stors),
                             physical_kerr_MHz=s["kerr_MHz"])
        e = SimpleNamespace(data=dict(xpts=a["xpts"], n_mean_corrected=a["n_mean_corrected"]),
                            analyze=lambda data=None: None)
        fit = A.fit_walk_node(stors, int(s["n"]), 2, hw_of=lambda *_: hw)
        return _out(fit(Data({}, {}, {}, {}, [], dict(expt=e, station=None))))
    return None
