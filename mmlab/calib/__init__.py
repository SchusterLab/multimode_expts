"""Calibration graphs on the new core: the nodes (mmlab/calib/qubit.py: readout, qubit; mmlab/calib/m1.py: ladder,
manipulate) and the labdev job that runs a phase.

    labdev submit bf5 mmlab.calib:run phase=qubit --config rebuild-graph-0.40mA
    labdev submit bf5 mmlab.calib:run phase=qubit only=t1_ge,t1_ef params='{"t1_ge": {"reps": 50}}'
    labdev submit bf5 mmlab.calib:run phase=ladder top=2 --config rebuild-graph-m1-0.40mA
    labdev submit bf5 mmlab.calib:run phase=manipulate rerun=q:qubit.f_ge     # only the nodes below a change

One job runs one phase: one labdev run per node (experiment `node.<name>`: data, fit, verdict, proposal), every
accepted value written with ctx.set_param (labdev records the run that set it). labdev stores a configuration version
when the job ends, so a phase is the checkpoint; `chain(...)` queues the phases as jobs chained with after_job (a phase
that stops ends ok=false, and labdev skips the jobs after it). `rerun` is worked out on the graph of all phases
(`full_graph`), so the same `rerun` given to each job of a chain runs, in each phase, what a change upstream reaches.
docs/labdev/nodes.md.
"""
from __future__ import annotations

import json
import time

from mmlab.core.node import Graph, LabdevBackend, Runner

ENTRY = "mmlab.calib:run"
PHASES = ("readout", "qubit", "ladder", "manipulate", "storage", "floquet", "acceptance")
STORS = (4, 5, 6, 7)


def stor_list(v) -> tuple[int, ...]:
    """`4`, `"4,5,6,7"`, `[4, 5]` -> (4,), (4, 5, 6, 7), (4, 5)."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (int(v),)
    if isinstance(v, str):
        v = v.strip().strip("[]").split(",")
    return tuple(int(x) for x in v if str(x).strip())


def phases(res_spec: bool = False, top: int = 2, stors=STORS, kerr: bool = False, walk_n: int = 3) -> dict:
    """{phase: [nodes]} of every phase, in ladder order. stors: the storage modes of the storage, Floquet and
    acceptance phases; walk_n: the photon number of the acceptance walk."""
    from . import acceptance, floquet, m1, qubit, storage
    st = stor_list(stors)
    return {**qubit.phases(res_spec=res_spec), **m1.phases(top=top, kerr=kerr), **storage.phases(stors=st),
            **floquet.phases(stors=st), **acceptance.phases(stors=st, n=int(walk_n))}


def graphs(**kw) -> dict:
    """{phase: Graph} of every phase, in ladder order (keywords: as phases())."""
    return {name: Graph(nodes) for name, nodes in phases(**kw).items()}


def full_graph(**kw) -> Graph:
    """One graph of every node of every phase, in run order: edges across phases (a new f_ge reaches the ladder)."""
    return Graph([n for nodes in phases(**kw).values() for n in nodes])


def rerun_by_phase(changed, **kw) -> dict:
    """{phase: [node names]} to run again after a change (node names or keys `target:key`), over all phases."""
    names = set(full_graph(**kw).rerun(changed))
    return {ph: [n.name for n in nodes if n.name in names] for ph, nodes in phases(**kw).items()}


def _names(v) -> list[str]:
    if v in (None, ""):
        return []
    return [x.strip() for x in (v.split(",") if isinstance(v, str) else v) if str(x).strip()]


def _bool(v) -> bool:
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "on")


def run(ctx, phase: str = "qubit", only: str = "", start_at: str = "", stop_at: str = "", rerun: str = "",
        params: str | dict = "", coupler_A: float | str | None = None, avoid_yoko: bool | str = False,
        res_spec: bool | str = False, top: int | str = 2, stors: str | list | int = STORS, kerr: bool | str = False,
        walk_n: int | str = 3, max_tries: int | str = 3, sim=None) -> dict:
    """A labdev job: the nodes of one phase. only: node names; rerun: node names or keys `target:key` whose nodes
    and everything below them run again (over all phases; the nodes of this phase); start_at / stop_at: node names;
    params: JSON {node: {param: value}}; top: the ladder's top photon number; stors: the storage modes (storage,
    floquet, acceptance; default 4,5,6,7); kerr: the manipulate phase ends with the Kerr node; walk_n: the photon
    number of the acceptance walk (default 3).
    Returns {ok, stopped, error, nodes: [...], written} (ok=false with `error` when a node stopped the phase)."""
    from mmlab.qubit import set_coupler
    kw = dict(res_spec=_bool(res_spec), top=int(top), stors=stor_list(stors), kerr=_bool(kerr), walk_n=int(walk_n))
    gs = graphs(**kw)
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
    only_ = _names(only) or None
    if only_ is None and _names(rerun):
        only_ = rerun_by_phase(_names(rerun), **kw)[phase]
        if not only_:
            return dict(ok=True, stopped=None, skipped_groups=[], nodes=[], written={}, phase=phase, seconds=0.0,
                        graph={k: v for k, v in g.edges.items()}, note=f"nothing in {phase} reads {rerun}")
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
