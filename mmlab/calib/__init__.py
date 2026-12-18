"""Calibration graphs on the new core: the nodes (mmlab/calib/qubit.py) and the labdev job that runs a phase.

    labdev submit bf5 mmlab.calib:run phase=qubit --config rebuild-graph-0.40mA
    labdev submit bf5 mmlab.calib:run phase=qubit only=t1_ge,t1_ef params='{"t1_ge": {"reps": 50}}'

One job runs one phase: one labdev run per node (experiment `node.<name>`: data, fit, verdict, proposal), every
accepted value written with ctx.set_param (labdev records the run that set it). labdev stores a configuration version
when the job ends, so a phase is the checkpoint; `chain(...)` queues the phases as jobs chained with after_job (a phase
that stops ends ok=false, and labdev skips the jobs after it). docs/labdev/nodes.md.
"""
from __future__ import annotations

import json
import time

from mmlab.core.node import Graph, LabdevBackend, Runner

ENTRY = "mmlab.calib:run"


def graphs(res_spec: bool = False) -> dict:
    """{phase: Graph} of every phase, in ladder order."""
    from . import qubit
    return {name: Graph(nodes) for name, nodes in qubit.phases(res_spec=res_spec).items()}


def _names(v) -> list[str]:
    if v in (None, ""):
        return []
    return [x.strip() for x in (v.split(",") if isinstance(v, str) else v) if str(x).strip()]


def _bool(v) -> bool:
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "on")


def run(ctx, phase: str = "qubit", only: str = "", start_at: str = "", stop_at: str = "", rerun: str = "",
        params: str | dict = "", coupler_A: float | str | None = None, avoid_yoko: bool | str = False,
        res_spec: bool | str = False, max_tries: int | str = 3, sim=None) -> dict:
    """A labdev job: the nodes of one phase. only: node names; rerun: node names or keys `target:key` whose nodes
    and everything below them run again; start_at / stop_at: node names; params: JSON {node: {param: value}}.
    Returns {ok, stopped, error, nodes: [...], written} (ok=false with `error` when a node stopped the phase)."""
    from mmlab.qubit import set_coupler
    gs = graphs(res_spec=_bool(res_spec))
    if phase not in gs:
        raise KeyError(f"no phase {phase!r}; there are {list(gs)}")
    g = gs[phase]
    log = getattr(ctx, "log", None) if callable(getattr(ctx, "log", None)) else print
    if not _bool(avoid_yoko):
        from mmlab.core.device import Device
        amps = Device.from_ctx(ctx).get("", "coupler.current") if coupler_A in (None, "") else float(coupler_A)
        if amps is None:
            raise RuntimeError("no coupler current: pass coupler_A (A) or avoid_yoko=true")
        set_coupler(ctx, float(amps), log=log)
    pr = json.loads(params) if isinstance(params, str) and params.strip() else dict(params or {})
    only_ = _names(only) or (g.rerun(_names(rerun)) if _names(rerun) else None)
    runner = Runner(g, LabdevBackend(ctx, sim=sim, log=log), max_tries=int(max_tries), log=log)
    t0 = time.time()
    rep = runner.run(only=only_, start_at=start_at or None, stop_at=stop_at or None, params=pr)
    rep.update(phase=phase, seconds=round(time.time() - t0, 1), graph={k: v for k, v in g.edges.items()})
    if rep["stopped"]:
        last = next(n for n in rep["nodes"] if n["node"] == rep["stopped"])["attempts"][-1]
        rep["error"] = f"stopped at {rep['stopped']}: {last['reason']}: {last['text']}"
    return rep


def chain(setup: str, config: str, phases=("readout", "qubit"), after: int | None = None, **params) -> list[int]:
    """Queue one job per phase (client side), each after the one before (labdev after_job): the configuration
    version of each phase is stored when its job ends, and a stopped phase stops the chain. -> job ids."""
    from labdev import client
    ids: list[int] = []
    for ph in phases:
        jid = client.submit(setup, ENTRY, params={"phase": ph, **params}, config=config, after=after)
        ids.append(jid)
        after = jid
    return ids
