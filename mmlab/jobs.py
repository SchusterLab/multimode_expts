"""labdev job entry points for the ported experiments.

    bin/labdev submit bf5 mmlab.jobs:run --wait experiment=single_qubit.amplitude_rabi:AmplitudeRabiExperiment \
        expt='{"start": 0, "step": 200, "expts": 51, "reps": 200, ...}'

`run` does what CharacterizationRunner.run_local does (cfg = calibration + datasets + expt; relax_delay override;
acquire; analyze), on a LabdevStation, and stores one labdev run: the Experiment's arrays, its scalar results, the
expt config and the figure of its own display(). `postprocess="module:function"` runs a runner-style postprocessor
`f(station, expt)`; every calibration value it changes on the station is stored as a labdev value (a native key, or
`mm.hardware.<path>` on a configuration in the v1 form: LabdevStation.calibration_writes), so the configuration
records which run set it.

Trust: `ok` is false until a port defines what makes its result trustworthy (`trusted(expt) -> bool` on the
Experiment class); labdev result lines then show the job as not trusted rather than claiming success.
"""
from __future__ import annotations

import importlib
import io
import json
from copy import deepcopy

import numpy as np

from slab import AttrDict

from . import base as _base
from .station import LabdevStation

PKG = "mmlab.experiments"


def experiment_class(spec: str):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod if mod.startswith("mmlab.") else f"{PKG}.{mod}"), cls)


# v1 bare names that more than one v1 module defines: the module of the port
BARE_NAMES = {"PulseProbeSpectroscopyExperiment": "single_qubit.pulse_probe_spectroscopy"}


class UnportedExperiment(RuntimeError):
    """An experiment class has no tProc v2 port in mmlab.experiments yet."""


def _scan(name: str) -> tuple[list, list]:
    """Classes called `name` defined in a module under mmlab.experiments; and the modules that failed to import."""
    import pkgutil
    pkg = importlib.import_module(PKG)
    found, broken = [], []
    for m in pkgutil.walk_packages(pkg.__path__, PKG + "."):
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
    """The mmlab port of a v1 experiment class: `Name` (as the notebooks' meas.<Name>) or `pkg.module.Name`.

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
            v1 = getattr(importlib.import_module("experiments"), name)
            candidates = [v1.__module__.removeprefix("experiments.")]
        except Exception:      # noqa: BLE001
            candidates = []
    for mod in candidates:
        try:
            c = getattr(importlib.import_module(f"{PKG}.{mod}"), name, None)
        except ModuleNotFoundError as err:
            if not str(err.name or "").startswith(f"{PKG}.{mod.split('.')[0]}"):
                raise
            c = None
        if isinstance(c, type):
            return c
    found, broken = _scan(name)
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise UnportedExperiment(f"{spec}: more than one port named {name}: "
                                 f"{', '.join(c.__module__ for c in found)}; name the module")
    msg = f"{spec}: no tProc v2 port of {name} in {PKG} yet (docs/labdev/port.md)"
    if broken:
        msg += f"; modules that did not import: {'; '.join(broken)}"
    raise UnportedExperiment(msg)


def _callable(spec: str):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def make(station: LabdevStation, cls, expt: dict) -> object:
    """The Experiment with its cfg, as the runner builds it."""
    e = cls(soccfg=station.soccfg, path=str(station.data_path), prefix=cls.__name__,
            config_file=str(station.hardware_config_file))
    e.im = station.im
    e.cfg = AttrDict(deepcopy(station.plain_cfg()))
    e.cfg.device.storage._ds_storage = station.ds_storage
    e.cfg.device.storage._ds_floquet = station.ds_floquet
    e.cfg.expt = AttrDict(expt)
    for path, value in dict(expt.get("device_overrides") or {}).items():
        _set_path(e.cfg.device, path, value)       # e.g. {"readout.gain": [600]}: this job only, config untouched
    if "relax_delay" in e.cfg.expt:
        e.cfg.device.readout.relax_delay = [e.cfg.expt.relax_delay]
    return e


def split_data(data: dict) -> tuple[dict, dict]:
    """-> (arrays, scalars) of an Experiment's data dict: numeric arrays are stored, numbers become results."""
    arrays, scalars = {}, {}
    for k, v in (data or {}).items():
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            scalars[k] = float(v)
            continue
        try:
            a = np.asarray(v)
        except Exception:      # noqa: BLE001
            continue
        if a.dtype.kind in "biufc" and a.size:
            arrays[k] = a.real if a.dtype.kind != "c" else a
    return arrays, scalars


def figure_png(expt, fit: bool = True) -> bytes | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.close("all")
    try:
        import inspect
        expt.display(**({"fit": fit} if "fit" in inspect.signature(expt.display).parameters else {}))
    except Exception as err:   # noqa: BLE001  (a display that fails must not lose the data)
        print(f"display failed: {err!r}")
        return None
    if not plt.get_fignums():
        return None
    buf = io.BytesIO()
    plt.gcf().savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close("all")
    return buf.getvalue()


def run(ctx, experiment: str, expt: dict | str | None = None, analyze: bool = True, postprocess: str = "",
        progress: bool = False):
    cls = experiment_class(experiment)
    expt = json.loads(expt) if isinstance(expt, str) else dict(expt or {})
    station = LabdevStation.from_ctx(ctx)
    e = make(station, cls, expt)
    station.set_coupler_for(e.cfg.expt)
    with live_preview(ctx, e.cfg.expt, cls.__name__.removesuffix("Experiment")):
        e.acquire(progress=progress)
    if analyze:
        e.analyze()
    before = station.calibration_state()
    if postprocess:
        _callable(postprocess)(station, e)
    updates = station.calibration_writes(before)
    for target, key, value in updates:
        ctx.set_param(key, value, target=target)
    arrays, scalars = split_data(e.data)
    trusted = getattr(cls, "trusted", None)
    reason = getattr(e, "trust_reason", None)          # experiments/trust.py: why the run is (not) trusted
    result = dict(scalars, ok=bool(trusted(e)) if callable(trusted) else False,
                  trust=(str(reason()) if callable(reason) else "experiment rule") if callable(trusted)
                  else "no trust rule for this experiment yet",
                  updated=[f"{t}:{k}" if t else k for t, k, _ in updates])
    name = cls.__name__.removesuffix("Experiment")
    ctx.save(name, arrays, result, cfg=dict(expt=e.cfg.expt, v2_wiring=station.hardware_cfg.get("_v2_report")),
             title=f"{name} (mmlab, tProc v2)", figure=figure_png(e, fit=analyze))
    return result


def _set_path(d: dict, path: str, value):
    """Set expt[path] where path is dotted, with integer parts as list indices ('flux_drive.1')."""
    parts = path.split(".")
    for p in parts[:-1]:
        d = d[int(p)] if isinstance(d, list) else d[p]
    last = parts[-1]
    if isinstance(d, list):
        d[int(last)] = value
    else:
        d[last] = value


def run_grid(ctx, experiment: str, expt: dict | str, key: str, values: list | str, gates: dict | str | None = None,
             progress: bool = False, xlabel: str = "sweep (expt units)", ylabel: str = ""):
    """One experiment repeated over `values` of one expt entry (`key`, dotted, list indices allowed), in ONE job: no
    per-job setup between rows (station, coupler ramp; ~30 s each). Each row is the experiment's own sweep (xpts);
    the result is a 2D map avgi/avgq[len(values), len(xpts)], shown live row by row. Example, a storage chevron:
    experiment=single_qubit.sideband_general:SidebandGeneralExperiment key=flux_drive.1 values=[868.2, 868.3, ...]
    with the expt sweeping the swap length. `gates` {expt key: gate sequence} compiles gate sequences with the current
    configuration into pulse tables (MM_dual_rail_base.get_prepulse_creator), e.g. {"pre_sweep_pulse": "photon:1"} for the
    M1 |1> preparation and {"post_sweep_pulse": "photon:1:last2"} for the e-f and f0-g1 pulses back (as autocal's
    storage spectroscopy); any other value is used as the gate list itself. xlabel / ylabel: the axis labels of the
    map, with units (ylabel defaults to `key`)."""
    cls = experiment_class(experiment)
    expt = json.loads(expt) if isinstance(expt, str) else dict(expt or {})
    values = json.loads(values) if isinstance(values, str) else list(values)
    station = LabdevStation.from_ctx(ctx)
    gates = json.loads(gates) if isinstance(gates, str) else dict(gates or {})
    if gates:
        from .dual_rail_base import MM_dual_rail_base
        mm = MM_dual_rail_base(station.hardware_cfg, station.soccfg)
        for k, g in gates.items():
            if isinstance(g, str) and g.startswith("photon:"):
                parts = g.split(":")
                n = int(parts[1])
                seq = list(mm.prep_man_photon(man_no=1, photon_no=n)) if n > 0 else []
                g = seq[-1:-3:-1] if len(parts) > 2 and parts[2] == "last2" else seq
            expt[k] = mm.get_prepulse_creator(g, station.hardware_cfg).pulse.tolist() if g else []
    name = cls.__name__.removesuffix("Experiment")
    rows_i, rows_q, xpts, stream = [], [], None, None
    for k, v in enumerate(values):
        cfg = deepcopy(expt)
        _set_path(cfg, key, v)
        e = make(station, cls, cfg)
        if k == 0:
            station.set_coupler_for(e.cfg.expt)
        e.acquire(progress=progress)
        x = np.asarray(e.data.get("xpts", np.arange(len(np.ravel(e.data["avgi"])))), float).ravel()
        i = np.asarray(e.data["avgi"], float).ravel()[:x.size]
        q = np.asarray(e.data["avgq"], float).ravel()[:x.size]
        rows_i.append(i)
        rows_q.append(q)
        xpts = x
        live = getattr(ctx, "live", None)
        if live is not None:
            try:
                if stream is None:
                    stream = live(f"{name} grid over {key}: I", kind="2d", yvals=[float(u) for u in values],
                                  xlabel=xlabel, ylabel=ylabel or key)
                stream.row(k, [float(u) for u in i], x=[float(u) for u in x])
            except Exception:       # noqa: BLE001  (a preview must never stop the measurement)
                live = None
        if hasattr(ctx, "progress"):
            ctx.progress(k + 1, len(values))
    arrays = dict(xpts=xpts, values=np.asarray(values, float), avgi=np.asarray(rows_i), avgq=np.asarray(rows_q))
    result = dict(key=key, n=len(values), ok=False, trust="grid: look at the map")
    ctx.save(f"{name}Grid", arrays, result, cfg=dict(expt=expt, key=key, values=values, xlabel=xlabel,
                                                      ylabel=ylabel or key),
             title=f"{name} over {key} (mmlab, tProc v2)")
    return result


def autocal(ctx, **params):
    """The autocal ladder as one job, one labdev run per step: mmlab.autocal.autocal (its docstring says how to submit)."""
    from .autocal import autocal as _autocal
    return _autocal(ctx, **params)


def sequential(ctx, name: str, **params):
    """A v1 sequential sweep (JPA current / gain, coupler current, RB depth) as one job: mmlab.sequential.sequential
    (its docstring says how to submit, and which labdev runs it stores)."""
    from .sequential import sequential as _sequential
    return _sequential(ctx, name, **params)


# what of the board's soccfg the port depends on: tProc, generators (by DAC port) and readouts (by ADC port)
_TPROC_KEYS = ("type", "revision", "f_time", "f_core", "pmem_size", "dmem_size", "wmem_size")
_GEN_KEYS = ("type", "dac", "fs", "maxlen", "samps_per_clk", "maxv", "has_dds", "f_fabric")
_RO_KEYS = ("adc", "ro_type", "fs", "f_output", "avg_maxlen", "buf_maxlen", "decimation", "has_weights")


def soccfg_diff(live: dict, snap: dict) -> list[str]:
    """Where a board's soccfg differs from the snapshot the port was built against (configs/soccfg_snapshot_v2.json),
    in the fields the port depends on; empty when the board is the one the port expects."""
    out = []
    for k in _TPROC_KEYS:
        a, b = live["tprocs"][0].get(k), snap["tprocs"][0].get(k)
        if a != b:
            out.append(f"tproc.{k}: board {a!r}, snapshot {b!r}")
    for what, keys in (("gens", _GEN_KEYS), ("readouts", _RO_KEYS)):
        la, sa = live.get(what) or [], snap.get(what) or []
        if len(la) != len(sa):
            out.append(f"{what}: board has {len(la)}, snapshot {len(sa)}")
        for i, (a, b) in enumerate(zip(la, sa)):
            for k in keys:
                if a.get(k) != b.get(k):
                    out.append(f"{what}[{i}].{k}: board {a.get(k)!r}, snapshot {b.get(k)!r}")
    return out


def board_info(ctx):
    """Read the board's soccfg and compare it with the snapshot the port was built against. Touches nothing else: no
    program runs, no Yokogawa or pump is set, and a v1 board is reported, not refused.

        bin/labdev submit bf5 mmlab.jobs:board_info --wait
    """
    from . import hw as HW
    boxes = ctx.instruments.role("qick_box")
    if not boxes:
        raise RuntimeError("the setup has no QICK box instrument (role qick_box)")
    soc, soccfg = boxes[0].board().connect()
    live = json.loads(json.dumps(soccfg.get_cfg() if hasattr(soccfg, "get_cfg") else soccfg._cfg, default=str))
    snap = HW.load_soccfg(HW.V2_SNAPSHOT)
    t = live["tprocs"][0]
    diff = soccfg_diff(live, snap) if t.get("type") == snap["tprocs"][0]["type"] else ["tProc v1 image: not compared"]
    result = dict(ok=not diff, tproc=t.get("type"), tproc_revision=t.get("revision"), f_time=t.get("f_time"),
                  sw_version=live.get("sw_version"), fw_timestamp=live.get("fw_timestamp"),
                  gens=[f"{g.get('dac')}:{g.get('type')}" for g in live.get("gens", [])],
                  readouts=[f"{r.get('adc')}:{r.get('ro_type')}" for r in live.get("readouts", [])],
                  differences=diff)
    ctx.save("BoardInfo", {}, result, cfg=dict(soccfg=live), title="board soccfg (mmlab)")
    return result


# ---- live preview ------------------------------------------------------------------------------------------------
LIVE_SHOW = ["amplitude", "phase"]


def live_x(expt, n: int):
    """The x values of a preview of n points: the experiment's sweep (start + step * k) when it has n points, else
    the point index."""
    try:
        if int(expt.get("expts")) == n and "start" in expt and "step" in expt:
            return float(expt["start"]) + float(expt["step"]) * np.arange(n), "sweep (expt.start + k * expt.step)"
    except (TypeError, ValueError):
        pass
    return np.arange(n, dtype=float), "point"


class live_preview:
    """While a job acquires: every MMProgramV2 acquisition sends its running average (first readout, first read per
    shot, all sweep points flattened) to one labdev live stream, I and Q, drawn as `LIVE_SHOW` (mmlab.base LIVE).
    Nothing happens without ctx.live (an older engine, the tests' contexts) or with expt.live = false. A stream is
    opened on the first data, so acquisitions without the averaged path open none."""

    def __init__(self, ctx, expt, name: str):
        self.ctx, self.expt, self.name = ctx, dict(expt or {}), name
        self.streams: dict = {}
        self.points: list = []
        self.point_prog = self.point_stream = None

    def sink(self, prog, avg, note: str):
        a = np.asarray(avg[0])[0]                   # first readout channel, first read: (*sweep dims, 2)
        i, q = a[..., 0].ravel(), a[..., 1].ravel()
        if i.size == 1:
            return self._point(prog, float(i[0]), float(q[0]), note)
        key = (id(prog), i.size)
        s = self.streams.get(key)
        if s is None:
            x, xlabel = live_x(self.expt, i.size)
            n = len(self.streams)
            s = self.ctx.live(self.name if not n else f"{self.name} ({n + 1})", kind="1d", show=LIVE_SHOW,
                              xlabel=xlabel, ylabel="I, Q (ADC units)")
            self.streams[key] = s
        else:
            x, _ = live_x(self.expt, i.size)
        s.replace(x, note=note, I=i, Q=q)

    def _point(self, prog, i: float, q: float, note: str):
        """An experiment that acquires one point per program (a Python loop over frequencies or lengths): one stream,
        a point per program, x from the experiment's sweep. The program is kept, so a new one is never taken for it."""
        if self.point_prog is not prog:
            self.point_prog = prog
            self.points.append((i, q))
        else:
            self.points[-1] = (i, q)                # the same program's later rounds refine its point
        n = len(self.points)
        xs, xlabel = live_x(self.expt, int(self.expt.get("expts") or 0))
        x = xs[:n] if len(xs) >= n else np.arange(n, dtype=float)
        if self.point_stream is None:
            self.point_stream = self.ctx.live(self.name, kind="1d", show=LIVE_SHOW, xlabel=xlabel if len(xs) >= n else "point",
                                              ylabel="I, Q (ADC units)")
        pts = np.asarray(self.points)
        self.point_stream.replace(x, note=f"point {n}" + (f" of {len(xs)}" if len(xs) else ""), I=pts[:, 0], Q=pts[:, 1])

    def __enter__(self):
        self.prev = _base.LIVE
        if callable(getattr(self.ctx, "live", None)) and self.expt.get("live", True) is not False:
            _base.LIVE = self.sink
        return self

    def __exit__(self, *exc):
        _base.LIVE = self.prev
        return False
