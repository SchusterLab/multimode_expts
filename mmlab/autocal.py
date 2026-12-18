"""The autocal ladder (experiments/autocal) as a labdev job, on the tProc v2 ports.

    bin/labdev submit bf5 mmlab.autocal:autocal --wait ladder=readout,qubit,ladder,manipulate
    bin/labdev submit bf5 mmlab.autocal:autocal --wait ladder=storage storage_mode=4 \
        overrides='{"*": {"reps": 50}}'

The readout, qubit, ladder and manipulate phases are node graphs on the new core (mmlab.calib, docs/labdev/nodes.md;
readout and qubit 2026-12-17, ladder and manipulate 2026-12-18): they run first in the job through mmlab.calib.run, in
that order, and need a native configuration; `ladder_top` sets the ladder's top photon number (the rest frame only).
`steps`, `start_at`, `stop_at` and `overrides` apply to the v1 phases after them (storage, floquet, acceptance;
mmlab.calib:run takes only=, rerun=, params= for the graph).

(`mmlab.jobs:autocal` is the same function.) Parameters:
  ladder     phases to run, comma separated, in ladder order: readout, qubit, ladder, manipulate, storage, floquet,
             acceptance, or `all` (default readout,qubit);
  steps      step names or patterns (`qubit.ge_*`), comma separated: only these steps of the phases, in ladder order;
  start_at, stop_at   the first and last step to run (AutocalRun.run);
  overrides  JSON {step name or pattern: {kwarg: value}}: merged over the step's run-time arguments (e.g. fewer reps on
             the simulator); `*` matches every step;
  coupler_A  the coupler current (A; default the configuration's coupler.current);
  ladder_top the ladder graph's top photon number (default 2); ladder_frame: 'rest' only (the graph has no driven
             frame);
  storage_mode  one storage mode or a list (`4,5,6,7`): the M1-Sj swaps of `storage`, and the modes of `floquet`
             (pi/40 swaps and the phase matrix of every ordered pair) and `acceptance` (readout calibration, then the
             walk from [walk_n, 0, ..]); walk_n (default 3);
  recover    true (default): run through experiments.autocal.supervise, with its recovery rules (wider scan, more
             reps, recentre, one retry after a job error, the fine scans again after a convergence failure) and its
             skip of a storage / Floquet mode that has no rule left (the mode keeps its values); false: plain
             AutocalRun.run, stop at the first failed check.

The v1 night plan of 2026-12-10 (measurement_notebooks/guan/20261210_autocal_night.py, Part B) is
`ladder=all ladder_top=3 storage_mode=4,5,6,7`: readout, qubit, ladder to |3>, manipulate, M1-S4..S7, Floquet S4..S7
with the 12-pair phase matrix, the walk n=3. Run it one node at a time (ladder=<phase>, start_at / stop_at).

What is reused unchanged from experiments/autocal: the Step tables, the order, the run loop (AutocalRun.run: checks,
the recentre retry, the stop at the first failed check), every evaluate() and its checks, the preprocessors, and the v1
runners in their local mode (CharacterizationRunner / SweepRunner run_local). What this module changes, by subclassing
AutocalRun:
  * classes: a step's class name resolves to the mmlab port (`port_class`), not to `experiments.<name>`. A class with
    no port makes that step fail with `UnportedExperiment` naming the class; the ladder stops there as on any error;
  * runners: local on the LabdevStation (use_queue=False), never the multimode job server;
  * storage: one labdev run per step (`ctx.save`, experiment `autocal.<step>`), saved when autocal records the step:
    the Experiment's arrays, the check numbers (ok = the step's check passed), the old/new values, autocal's step figure;
  * write-back: after each step's run, every calibration value that differs from what was last written goes to
    ctx.set_param (LabdevStation.calibration_writes, as mmlab.jobs.run), so each value records the run that set it.
    On a native configuration these are native keys (a dataset cell is a key of its row target, `M1-S4:swap.freq`);
    on one in the v1 form `mm.hardware.<path>`, and a changed dataset goes back as its whole CSV text
    (`mm.storage_swap_csv` / `mm.floquet_swap_csv`). autocal's end-of-phase config versions
    (`snapshot`) are not made: labdev's configuration is the version record (one version per job, store_config).

A stopped ladder (failed check, error, unported class) is not a failed job: it returns ok=false with `error` naming the
step and the reason (labdev marks the job done but not ok); the runs and values of the steps before it are kept.
"""
from __future__ import annotations

import fnmatch
import importlib
import json
import pkgutil
import time
from copy import deepcopy
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from experiments.autocal import _core, _floquet, _storage, _walk, default_phases  # noqa: E402
from experiments.autocal._core import AutocalRun, AutocalStop, Phase, default_pre, generic_seconds, supervise  # noqa: E402
from experiments.characterization_runner import CharacterizationRunner  # noqa: E402
from experiments.sweep_runner import SweepRunner  # noqa: E402
from slab import AttrDict  # noqa: E402

from . import jobs  # noqa: E402
from .station import LabdevStation  # noqa: E402

PORTS = "mmlab.experiments"
PHASES = ("readout", "qubit", "ladder", "manipulate", "storage", "floquet", "acceptance")
GRAPH = ("readout", "qubit", "ladder", "manipulate")   # node graphs on the new core (mmlab.calib), first, in this job
ON_REQUEST = ("storage_rabi",)          # phases run only when named in `ladder`, never by `all`


# Bare names that more than one v1 module defines: v1's `experiments.<Name>` is then whichever module experiments/
# __init__.py imported last, which follows the directory listing order (qubit_cavity's PulseProbeSpectroscopyExperiment
# on Linux, single_qubit/pulse_probe_spectroscopy's on Windows). These are resolved by this table instead.
BARE_NAMES = {"PulseProbeSpectroscopyExperiment": "single_qubit.pulse_probe_spectroscopy"}


class UnportedExperiment(RuntimeError):
    """A step's experiment class has no tProc v2 port in mmlab.experiments yet."""


# ------------------------------------------------------------------------------------------------ classes
def _scan(name: str) -> tuple[list, list]:
    """Classes called `name` defined in a module under mmlab.experiments; and the modules that failed to import."""
    pkg = importlib.import_module(PORTS)
    found, broken = [], []
    for m in pkgutil.walk_packages(pkg.__path__, PORTS + "."):
        if m.ispkg:
            continue
        try:
            mod = importlib.import_module(m.name)
        except Exception as err:      # noqa: BLE001  (a module being ported must not hide the others)
            broken.append(f"{m.name} ({type(err).__name__}: {err})")
            continue
        c = getattr(mod, name, None)
        if isinstance(c, type) and c.__module__ == m.name:
            found.append(c)
    return found, broken


def port_class(spec: str):
    """The mmlab port of an autocal step's class: `Name` (as the notebooks' meas.<Name>) or `pkg.module.Name`.

    1. the module of the same path under mmlab.experiments (`single_qubit.t2_cavity.CavityRamseyExperiment` ->
       mmlab.experiments.single_qubit.t2_cavity; a bare name: the module v1's `experiments.<Name>` comes from, or the
       module BARE_NAMES gives for names more than one v1 module defines);
    2. else the one class of that name defined anywhere under mmlab.experiments.
    Raises UnportedExperiment naming the class when there is none (or more than one)."""
    *path, name = spec.split(".")
    if path:
        candidates = [".".join(path)]
    elif name in BARE_NAMES:
        candidates = [BARE_NAMES[name]]
    else:
        try:
            v1 = _core.resolve(spec)
            candidates = [v1.__module__.removeprefix("experiments.")]
        except Exception:      # noqa: BLE001
            candidates = []
    for mod in candidates:
        try:
            c = getattr(importlib.import_module(f"{PORTS}.{mod}"), name, None)
        except ModuleNotFoundError as err:
            if not str(err.name or "").startswith(f"{PORTS}.{mod.split('.')[0]}"):
                raise
            c = None
        if isinstance(c, type):
            return c
    found, broken = _scan(name)
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise UnportedExperiment(f"{spec}: more than one port named {name}: "
                                 f"{', '.join(c.__module__ for c in found)}; name the module in the step")
    msg = f"{spec}: no tProc v2 port of {name} in {PORTS} yet (docs/labdev/port.md)"
    if broken:
        msg += f"; modules that did not import: {'; '.join(broken)}"
    raise UnportedExperiment(msg)


def port_status(phases) -> list[dict]:
    """[{step, expt, port | error}] for the steps that run an experiment: which classes are ported."""
    out = []
    for ph in phases:
        for st in ph.steps:
            if st.expt is None:
                continue
            for spec in (st.expt, getattr(st, "program", None)):
                if spec is None:
                    continue
                try:
                    c = port_class(spec)
                    out.append(dict(step=st.name, expt=spec, port=f"{c.__module__}:{c.__name__}"))
                except UnportedExperiment as err:
                    out.append(dict(step=st.name, expt=spec, error=str(err)))
    return out


# ------------------------------------------------------------------------------------------------ steps
def _names(s) -> list[str]:
    if s is None or s == "":
        return []
    return [x.strip() for x in (s.split(",") if isinstance(s, str) else s) if x.strip()]


def select(phases, ladder="readout,qubit", steps=None, overrides=None) -> list:
    """The phases named in `ladder` (or `all`), restricted to the step names / patterns in `steps`, with `overrides`
    ({pattern: kwargs}) merged over the matching steps' run-time arguments. Order: the ladder's."""
    want = _names(ladder) or ["all"]
    names = [p.name for p in phases]
    if "all" in want:                                    # on-request phases stay out of `all`
        phases = [p for p in phases if p.name not in ON_REQUEST or p.name in want]
    else:
        bad = [w for w in want if w not in names]
        if bad:
            raise ValueError(f"unknown phase(s) {bad}; the ladder has {names}")
        phases = [p for p in phases if p.name in want]
    pats = _names(steps)
    if pats:
        every = [s.name for p in phases for s in p.steps]
        bad = [p for p in pats if not fnmatch.filter(every, p)]
        if bad:
            raise ValueError(f"no step matches {bad} in phases {[p.name for p in phases]}; steps: {every}")
        phases = [replace(p, steps=[s for s in p.steps if any(fnmatch.fnmatchcase(s.name, q) for q in pats)])
                  for p in phases]
        phases = [p for p in phases if p.steps]
    ov = (json.loads(overrides) if overrides.strip() else {}) if isinstance(overrides, str) else dict(overrides or {})
    if ov:
        def patched(st):
            extra = {}
            for pat, kv in ov.items():
                if fnmatch.fnmatchcase(st.name, pat):
                    extra.update(kv)
            if not extra:
                return st
            new = replace(st, kwargs=lambda s, f=st.kwargs, x=extra: {**f(s), **x})
            if hasattr(st, "program"):                   # a plain attribute (autocal._floquet), not a field
                new.program = st.program
            return new
        phases = [replace(p, steps=[patched(s) for s in p.steps]) for p in phases]
    return phases


# ------------------------------------------------------------------------------------------------ the run
class _LocalRunner:
    """A v1 runner in local mode that hands the Experiment it ran to the labdev run (for its arrays)."""

    def __init__(self, runner, owner: "LabdevAutocal", step, cls):
        self.runner, self.owner, self.step, self.cls = runner, owner, step, cls
        self.last_job_ids: list = []

    def execute(self, **kw):
        self.owner._expect(self.step)
        merged = {**dict(self.step.defaults or {}), **kw}
        self.owner.station.set_coupler_for(merged)       # as the multimode worker before every job
        expt = self.runner.execute(use_queue=False, **kw)
        self.owner._current = dict(expt=expt, cls=self.cls)
        return expt


class LabdevAutocal(AutocalRun):
    """AutocalRun on a LabdevStation inside a labdev job: mmlab ports, local runners, one labdev run per step,
    calibrated values written back with ctx.set_param."""

    def __init__(self, ctx, station: LabdevStation, phases, coupler_A=None):
        super().__init__(station, None, phases, out_dir=station.autocalib_path, coupler_A=coupler_A, log=False)
        self.ctx = ctx
        self._current = None
        self._stored = 0
        self._total = 0
        self.updated: list[str] = []
        self._written = station.calibration_state()

    # ---- what autocal does through the job server, here on the station
    def _runner(self, step):
        cls = port_class(step.expt)
        pre = step.preprocessor or default_pre
        defaults = AttrDict(dict(step.defaults))
        prog = getattr(step, "program", None)            # QsimExperiment steps name their program (autocal._floquet)
        extra = dict(ExptProgram=port_class(prog)) if prog else {}
        if step.sweep:
            r = SweepRunner(station=self.station, ExptClass=cls, default_expt_cfg=defaults, sweep_param=step.sweep,
                            preprocessor=pre, postprocessor=None, live_plot=False, job_client=None, use_queue=False,
                            **extra)
        else:
            r = CharacterizationRunner(station=self.station, ExptClass=cls, default_expt_cfg=defaults, preprocessor=pre,
                                       postprocessor=None, job_client=None, use_queue=False, show=False, **extra)
        return _LocalRunner(r, self, step, cls)

    def snapshot(self, phase, stopped_at=None):
        """autocal saves config versions per phase; here every value went to labdev when its step was stored."""
        ids = dict(phase=phase.name, labdev="values written per step (ctx.set_param)")
        if stopped_at:
            ids["partial, stopped at"] = stopped_at
        self.record["snapshots"].append(ids)
        self._save()
        return ids

    def run(self, phases=None, start_at=None, stop_at=None):
        from slab.experiment import Experiment
        Experiment._active_station = self.station          # the v1 runners' Experiments take `im` from it
        # supervise calls run() again after a recovery: the total is what is stored so far plus what is left
        self._total = self._stored + len([1 for _, st in self.steps(phases, start_at, stop_at)])
        return super().run(phases, start_at, stop_at)

    # ---- labdev: a run per step, values back
    def _expect(self, step):
        expect = getattr(self.ctx, "expect", None)
        if not callable(expect):
            return
        try:
            kw, cfg, sweep_kw = self.build(step)
            expect(int(sweep_kw.get("sweep_npts", 1)) * (step.seconds or generic_seconds)(cfg, kw))
        except Exception:      # noqa: BLE001  (an estimate must not stop a calibration)
            pass

    def _write_back(self) -> list[str]:
        keys = []
        for target, key, value in self.station.calibration_writes(self._written):
            self.ctx.set_param(key, value, target=target)
            keys.append(f"{target}:{key}" if target else key)
        self._written = self.station.calibration_state()
        self.updated += [k for k in keys if k not in self.updated]
        return keys

    def _store_step(self, rec: dict):
        cur, self._current = self._current, None
        expt = cur["expt"] if cur else None
        arrays = jobs.split_data(getattr(expt, "data", None) or {})[0] if expt is not None else {}
        info = rec.get("info") or {}
        result = {k: float(v) for k, v in info.items()
                  if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)}
        reason = rec.get("error") or info.get("reason")
        result.update(ok=bool(rec.get("ok")), step=rec["step"], phase=rec["phase"], source=rec.get("source", ""),
                      seconds=rec.get("seconds"), info=info, changes=rec.get("changes", []),
                      applied=bool(rec.get("ok")) and bool(rec.get("changes")))
        if reason:
            result["reason"] = str(reason)
        if rec.get("recentred_retry"):
            result["recentred_retry"] = rec["recentred_retry"]
        cls = cur["cls"] if cur else None
        cfg = dict(step=rec["step"], source=rec.get("source", ""),
                   port=f"{cls.__module__}:{cls.__name__}" if cls else None,
                   expt=_plain(dict(expt.cfg.expt)) if expt is not None and "expt" in getattr(expt, "cfg", {}) else None,
                   v2_wiring=self.station.hardware_cfg.get("_v2_report"))
        figure = None
        if rec.get("figure"):
            try:
                figure = (self.dir / rec["figure"]).read_bytes()
            except OSError:
                figure = None
        if figure is None and expt is not None and not self.station.is_mock:
            figure = jobs.figure_png(expt)
        status = "ERROR" if rec.get("error") else "OK" if rec.get("ok") else "FAILED"
        title = f"autocal {rec['step']}: {status}" + (f" ({str(reason)[:120]})" if reason and status != "OK" else "")
        self.ctx.save(f"autocal.{rec['step']}", arrays, json.loads(json.dumps(result, default=_core._json_default)),
                      cfg=json.loads(json.dumps(cfg, default=_core._json_default)), title=title, figure=figure)
        rec["labdev_run"] = getattr(self.ctx, "last_code", None)
        rec["updated"] = self._write_back()

    def _save(self):
        steps = self.record["steps"]
        while self._stored < len(steps):
            self._store_step(steps[self._stored])
            self._stored += 1
            progress = getattr(self.ctx, "progress", None)
            if callable(progress) and self._total:
                progress(min(self._stored, self._total), self._total)
        super()._save()


def _plain(v):
    return json.loads(json.dumps(v, default=_core._json_default))


# ------------------------------------------------------------------------------------------------ job entry
def autocal(ctx, ladder: str = "readout,qubit", steps: str = "", start_at: str = "", stop_at: str = "",
            overrides: str | dict = "", coupler_A: float | None = None, ladder_top: int = 2,
            storage_mode: int | str | list = 4, ladder_frame: str = "rest", walk_n: int = 3, recover: bool = True,
            station: LabdevStation | None = None) -> dict:
    """Run the autocal ladder (or the named phases / steps) on the setup; see the module docstring.
    Returns {ok, steps: [{step, ok, run, reason, updated}], updated, error (when stopped), unported, recoveries,
    skipped, graph: [the mmlab.calib report of each graph phase]}.

    The readout, qubit, ladder and manipulate phases are node graphs on the new core (mmlab/calib,
    docs/labdev/nodes.md): they run first, in this job, through mmlab.calib.run (one run per node, values with
    ctx.set_param), and need a configuration with native keys (mmlab.migrate:native). The v1 phases after them
    (storage, floquet, acceptance) read the values the graph wrote."""
    want = _names(ladder) or ["all"]
    graph_phases = [p for p in GRAPH if "all" in want or p in want]
    if "all" in want:
        rest = [p for p in PHASES if p not in GRAPH] + [p for p in want if p in ON_REQUEST]
    else:
        rest = [p for p in want if p not in GRAPH]
    graph: list[dict] = []
    if graph_phases:
        from mmlab import calib
        from mmlab.core.device import is_native
        if not is_native(ctx.device()):
            raise RuntimeError(f"readout/qubit/ladder/manipulate phases need a native configuration: run "
                               f"mmlab.migrate:native first (asked for {', '.join(graph_phases)}; they are node "
                               f"graphs, mmlab.calib; nothing ran)")
        if str(ladder_frame) != "rest":
            raise ValueError(f"ladder_frame={ladder_frame!r}: the ladder graph has the rest frame only "
                             f"(docs/labdev/nodes.md); nothing ran")
        for ph in graph_phases:
            rep = calib.run(ctx, phase=ph, coupler_A=coupler_A, top=int(ladder_top))
            graph.append(rep)
            if not rep["ok"]:
                return dict(ok=False, error=f"graph phase {ph}: {rep.get('error')}", graph=_plain(graph), steps=[],
                            n_steps=0, n_planned=0, updated=sorted({k for g in graph for k in g["written"]}),
                            unported=[], recoveries=[], skipped=[])
        if not rest:
            return dict(ok=True, graph=_plain(graph), steps=[], n_steps=0, n_planned=0,
                        updated=sorted({k for g in graph for k in g["written"]}), unported=[], recoveries=[],
                        skipped=[])
        ladder = ",".join(rest)
    station = station or LabdevStation.from_ctx(ctx)
    phases = build_phases(station, storage_mode=storage_mode, walk_n=walk_n)
    phases = select(phases, ladder, steps, overrides)
    run = LabdevAutocal(ctx, station, phases, coupler_A=None if coupler_A in (None, "") else float(coupler_A))
    planned = [st.name for _, st in run.steps(None, start_at or None, stop_at or None)]
    if not planned:
        raise ValueError(f"no step to run (ladder={ladder!r} steps={steps!r} start_at={start_at!r} stop_at={stop_at!r})")
    ports = [p for p in port_status(phases) if p["step"] in planned]
    unported = [p for p in ports if "error" in p]
    print(f"[autocal] {len(planned)} step(s): {', '.join(planned)}")
    for p in unported:
        print(f"[autocal] not ported: {p['error']}")
    t0, error = time.time(), None
    try:
        if _bool(recover):
            supervise(run, start_at=start_at or None, stop_at=stop_at or None)
        else:
            run.run(start_at=start_at or None, stop_at=stop_at or None)
    except AutocalStop as stop:
        error = f"stopped at {stop}"
    done = [dict(step=s["step"], ok=bool(s.get("ok")), run=s.get("labdev_run"),
                 **({"reason": str(s.get("error") or (s.get("info") or {}).get("reason"))}
                    if not s.get("ok") else {}),
                 updated=s.get("updated", [])) for s in run.record["steps"]]
    out = dict(ok=error is None and bool(done), steps=done, n_steps=len(done), n_planned=len(planned),
               updated=run.updated, seconds=round(time.time() - t0, 1),
               unported=[p["expt"] for p in unported], record=str(run.dir),
               recoveries=_plain(run.record.get("recoveries", [])), skipped=_plain(run.record.get("skipped", [])))
    if graph:
        out["graph"] = _plain(graph)
        out["updated"] = sorted({k for g in graph for k in g["written"]}) + list(run.updated)
    if error:
        out["error"] = error
    return out


def storage_modes(v) -> list[int]:
    """`4`, `"4,5,6,7"`, `[4, 5]` -> a list of storage mode numbers."""
    if isinstance(v, (int, np.integer)):
        return [int(v)]
    if isinstance(v, str):
        v = v.strip().strip("[]").split(",")
    return [int(x) for x in v if str(x).strip()]


def build_phases(station, storage_mode=4, walk_n=3) -> list:
    """The v1 phases after the node graphs, in order: experiments.autocal.default_phases (storage), then floquet and
    acceptance on the same storage modes (as the 12-10 night plan, plan_b), and storage_rabi (on request)."""
    stors = storage_modes(storage_mode)
    return (default_phases(station, storage_mode=stors if len(stors) > 1 else stors[0])
            + _floquet.phases(stors=stors) + _walk.phases(stors=stors, n=int(walk_n))
            + _storage.rabi_phases(stors))


def _bool(v) -> bool:
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "on")
