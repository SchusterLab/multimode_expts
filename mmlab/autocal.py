"""Autocal as one labdev job: the calibration phases of mmlab.calib (node graphs on the new core) in ladder order.

    labdev submit bf5 mmlab.autocal:autocal ladder=readout,qubit,ladder,manipulate --config rebuild-graph-0.40mA
    labdev submit bf5 mmlab.autocal:autocal ladder=storage,floquet,acceptance storage_mode=4,5,6,7

Every phase is a graph (docs/labdev/nodes.md): readout, qubit (mmlab/calib/qubit.py), ladder, manipulate
(mmlab/calib/m1.py), storage (mmlab/calib/storage.py), floquet (mmlab/calib/floquet.py), acceptance
(mmlab/calib/acceptance.py). This job runs them one after the other through mmlab.calib.run and stops at the first
phase that stops (ok false, with `error` naming the node and the reason; the values written before it stay, and
labdev stores the configuration version at job end). For one configuration version per phase, chain the phases as
jobs instead (mmlab.calib.chain).

Parameters:
  ladder        phases, comma separated, in ladder order, or `all` (default readout,qubit);
  only          node names (over the phases asked for); start_at / stop_at: node names of the first / last phase;
  rerun         node names or keys `target:key`: in each phase, only the nodes a change reaches;
  params        JSON {node: {param: value}};
  coupler_A     the coupler current (A; default the configuration's coupler.current);
  ladder_top    the ladder's top photon number (default 2); kerr: the manipulate phase ends with the Kerr node;
  storage_mode  the storage modes of storage, floquet and acceptance (`4,5,6,7`, the default); walk_n (default 3).
Needs a configuration with native keys (mmlab.migrate:native; mmlab.migrate:storage_keys for the storage keys).
"""
from __future__ import annotations

import time

PHASES = ("readout", "qubit", "ladder", "manipulate", "storage", "floquet", "acceptance")


def _names(s) -> list[str]:
    if s is None or s == "":
        return []
    return [x.strip() for x in (s.split(",") if isinstance(s, str) else s) if str(x).strip()]


def autocal(ctx, ladder: str = "readout,qubit", only: str = "", start_at: str = "", stop_at: str = "",
            rerun: str = "", params: str | dict = "", coupler_A: float | str | None = None, ladder_top: int | str = 2,
            kerr: bool | str = False, storage_mode: str | int | list = "4,5,6,7", walk_n: int | str = 3,
            sim=None) -> dict:
    """Run the phases in `ladder` (see the module doc). -> {ok, phases: [mmlab.calib.run report per phase], updated,
    seconds, error (when a phase stopped)}."""
    from mmlab import calib
    from mmlab.core.device import is_native
    want = _names(ladder) or ["readout", "qubit"]
    if "all" in want:
        want = list(PHASES)
    bad = [p for p in want if p not in PHASES]
    if bad:
        raise ValueError(f"unknown phase(s) {bad}; the ladder has {list(PHASES)}")
    if not is_native(ctx.device()):
        raise RuntimeError("autocal needs a native configuration: run mmlab.migrate:native first (nothing ran)")
    phases = [p for p in PHASES if p in want]
    only_ = set(_names(only))
    t0 = time.time()
    reports: list[dict] = []
    error = None
    for k, ph in enumerate(phases):
        kw = dict(phase=ph, coupler_A=coupler_A, top=ladder_top, kerr=kerr, stors=storage_mode, walk_n=walk_n,
                  rerun=rerun, params=params, sim=sim, avoid_yoko=k > 0 or sim is not None)
        names = [n.name for n in calib.graphs(top=int(ladder_top), kerr=calib._bool(kerr),
                                              stors=calib.stor_list(storage_mode), walk_n=int(walk_n))[ph]]
        if only_:
            sel = [n for n in names if n in only_]
            if not sel:
                continue
            kw["only"] = ",".join(sel)
        if start_at and k == 0:
            kw["start_at"] = start_at
        if stop_at and k == len(phases) - 1:
            kw["stop_at"] = stop_at
        rep = calib.run(ctx, **kw)
        reports.append(rep)
        if not rep["ok"]:
            error = f"phase {ph}: {rep.get('error')}"
            break
    out = dict(ok=error is None, phases=reports, updated=sorted({k for r in reports for k in r.get("written", {})}),
               seconds=round(time.time() - t0, 1))
    if error:
        out["error"] = error
    return out
