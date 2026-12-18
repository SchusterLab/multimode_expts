"""Run a scan: compile, acquire, fit, and store one labdev run.

    scan = Scan("ge_ramsey", timeline, coords=[Coord("wait", "us")], fit=my_fit, reps=200)
    data = acquire(scan, soc, soccfg, wiring)           # offline or inside a job
    result = run(ctx, scan)                             # a labdev job: one run with the arrays and the fit

A `Scan` is a timeline (or, for a structure sweep, one timeline per outer value: `Outer`) plus what to do with the
data: which read is the signal, the coordinates, and the estimator. The estimator is a function of `Data` that
returns a flat dict (`ok`, `reason`, named values, `<name>_err`): fitting/ functions wrapped by the experiment.

`run(ctx, scan)`: the board from ctx (the setup's `qick_box` instrument; a setup with `backend: sim` gets the core's
mock board, answered by `sim` when given), the wiring from the setup description (`mm_hw`), live data through
ctx.live while acquiring, then ONE ctx.save: arrays (each read's averaged IQ; single shots when asked), the
estimator's result, the timeline (JSON), the compiler's report, and a figure. No station object
(docs/labdev/rebuild.md decision 4). Values are not written here: proposing and writing changes is the calibration
node's job (mmlab/core/node.py, stream D).

Data layout: `Data.z[read]` is complex, shape (*outer, *loops); `Data.shots[read]` (shots=True) is complex,
shape (*outer, reps, *loops). IQ in ADC units per readout cycle (qick's length normalisation).

Pure except for the compile call (qick) and ctx; no labdev import at module level.
"""
from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .readout import ShotLayout
from .timeline import Timeline


@dataclass(frozen=True)
class Coord:
    """One coordinate of the data. `axis`: a timeline sweep axis (values from the compiler: a swept delay's played
    values, else `values`), or the outer loop's name."""
    axis: str
    unit: str = ""
    values: Any = None          # None: from the compiler's report (delay axes) or the loop index
    label: str = ""
    scale: float = 1.0          # x = scale * the axis values (an echo's total wait from its swept half-wait)
    param: str = ""             # take the played values of the first swept pulse `param` (freq, gain, length) on
                                # this axis from the compiler (qick rounds a sweep's start and step)


@dataclass(frozen=True)
class Outer:
    """A structure sweep: one timeline per value (a pulse count, a Gaussian length): `build(value) -> Timeline`."""
    name: str
    values: tuple
    build: Callable
    unit: str = ""


@dataclass
class Scan:
    name: str
    timeline: Timeline | None
    coords: list = field(default_factory=list)    # hardware axes, outermost first (without the outer loop)
    fit: Callable | None = None
    signal: str = "m"
    reps: int = 100
    rounds: int = 1
    shots: bool = False
    outer: Outer | None = None
    meta: dict = field(default_factory=dict)       # saved with the run (the experiment's parameters)
    title: str = ""

    def timelines(self):
        if self.outer is None:
            yield None, self.timeline
        else:
            for v in self.outer.values:
                yield v, self.outer.build(v)


@dataclass
class Data:
    x: dict                     # {coord axis: values}, outermost first (outer loop first when there is one)
    units: dict
    z: dict                     # {read: complex (*outer, *loops)}
    shots: dict                 # {read: complex (*outer, reps, *loops)} when Scan.shots
    reads: list
    report: dict                # the compiler's report (of the first timeline)

    @property
    def signal_axes(self) -> list:
        return list(self.x)


def _coords(scan: Scan, report: dict) -> tuple[dict, dict]:
    x, units = {}, {}
    if scan.outer is not None:
        x[scan.outer.name] = np.asarray(scan.outer.values, float)
        units[scan.outer.name] = scan.outer.unit
    axes = report.get("axes", {})
    loops = dict(report.get("loops", []))
    for c in scan.coords:
        hits = [s["values"] for s in report.get("swept", []) if c.param and s["axis"] == c.axis and s["par"] == c.param]
        if hits:
            v = np.asarray(hits[0], float) * c.scale
        elif c.values is not None:
            v = np.asarray(c.values, float)
        elif c.axis in axes:
            v = np.asarray(axes[c.axis], float) * c.scale
        else:
            raise KeyError(f"coordinate {c.axis!r} is not a sweep axis of the timeline (axes: {list(axes)})")
        if c.axis in loops and len(v) != loops[c.axis]:
            raise ValueError(f"coordinate {c.axis!r} has {len(v)} values, the loop {loops[c.axis]}")
        x[c.axis] = v
        units[c.axis] = c.unit
    return x, units


def acquire(scan: Scan, soc, soccfg, wiring: dict, progress: Callable | None = None, live: Callable | None = None,
            compile_kw: dict | None = None) -> Data:
    """Compile and run every timeline of the scan. progress(done, total); live(data_so_far) after each timeline."""
    from .compile import compile as _compile
    from .mock import MockQickSocV2
    z: dict = {}
    shots: dict = {}
    report0: dict = {}
    reads: list = []
    items = list(scan.timelines())
    for k, (_, tl) in enumerate(items):
        prog, report = _compile(tl, soccfg, wiring, reps=scan.reps, **(compile_kw or {}))
        if k == 0:
            report0, reads = report, list(report["reads"])
        elif list(report["reads"]) != reads:
            raise ValueError(f"outer point {k}: reads {report['reads']} differ from the first point's {reads}")
        layout = ShotLayout(tuple(reads), tuple(tuple(x) for x in report["loops"]))
        if isinstance(soc, MockQickSocV2):          # the mock board's simulator (mmlab.core.sim); never a Pyro proxy
            soc.load_timeline(tl, wiring)
        avg = prog.acquire(soc, rounds=scan.rounds, progress=False)
        for r, v in layout.averages(avg[0]).items():
            z.setdefault(r, []).append(v)
        if scan.shots:
            ro = report["readouts"][0]
            raw = np.asarray(prog.get_raw()[0], float) / ro["window_cycles"]
            for r, v in layout.shots(raw).items():
                shots.setdefault(r, []).append(v)
        if progress is not None:
            progress(k + 1, len(items))
        if live is not None:
            try:
                live({r: np.asarray(v) for r, v in z.items()}, k + 1, len(items))
            except Exception:       # noqa: BLE001  (a preview must never stop the measurement)
                live = None
    one = scan.outer is None
    z = {r: (v[0] if one else np.asarray(v)) for r, v in z.items()}
    shots = {r: (v[0] if one else np.asarray(v)) for r, v in shots.items()}
    x, units = _coords(scan, report0)
    return Data(x=x, units=units, z=z, shots=shots, reads=reads, report=report0)


def analyze(scan: Scan, data: Data) -> dict:
    """The scan's estimator on the data; a failing estimator gives ok=False with the reason (never raises)."""
    if scan.fit is None:
        return dict(ok=False, reason="no estimator for this scan")
    try:
        out = dict(scan.fit(data))
    except Exception as e:      # noqa: BLE001
        return dict(ok=False, reason=f"estimator failed: {type(e).__name__}: {e}")
    out.setdefault("ok", False)
    out.setdefault("reason", "")
    return out


def arrays(data: Data) -> tuple[dict, dict]:
    """-> (arrays, axes description) for ctx.save: coordinates, I and Q of every read, single shots."""
    out: dict = {}
    axes: dict = {}
    dims = list(data.x)
    for k, v in data.x.items():
        out[k] = np.asarray(v)
        axes[k] = dict(label=k, unit=data.units.get(k, ""))
    for r, v in data.z.items():
        for part, f in (("I", np.real), ("Q", np.imag)):
            out[f"{r}_{part}"] = f(v)
            axes[f"{r}_{part}"] = dict(label=f"{r} {part}", unit="ADC", **({"dims": dims} if np.ndim(v) == len(dims) else {}))
    for r, v in data.shots.items():
        out[f"{r}_shots_I"], out[f"{r}_shots_Q"] = np.real(v), np.imag(v)
    return out, axes


def figure(scan: Scan, data: Data, result: dict) -> bytes | None:
    """The signal read against the coordinates (I and Q; a map of |z| in 2D), with the result's main numbers."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:           # noqa: BLE001
        return None
    z = data.z.get(scan.signal)
    if z is None:
        return None
    plt.close("all")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    dims = list(data.x)
    if np.ndim(z) == 1 and len(dims) >= 1:
        x = data.x[dims[-1]]
        ax.plot(x, np.real(z), ".-", label="I")
        ax.plot(x, np.imag(z), ".-", label="Q")
        curve = result.get("_curve")
        if curve is not None:
            ax.plot(curve[0], curve[1], "k-", lw=1, label="fit")
        ax.set_xlabel(f"{dims[-1]} ({data.units.get(dims[-1], '')})")
        ax.set_ylabel(f"{scan.signal} (ADC)")
        ax.legend(fontsize=7)
    elif np.ndim(z) == 2 and len(dims) >= 2:
        ax.pcolormesh(data.x[dims[1]], data.x[dims[0]], np.abs(z), shading="auto")
        ax.set_xlabel(f"{dims[1]} ({data.units.get(dims[1], '')})")
        ax.set_ylabel(f"{dims[0]} ({data.units.get(dims[0], '')})")
    else:
        plt.close(fig)
        return None
    keys = [k for k, v in result.items() if not k.startswith("_") and isinstance(v, (int, float)) and not
            isinstance(v, bool)][:5]
    ax.set_title(f"{scan.title or scan.name}: " + ("ok" if result.get("ok") else f"not ok: {result.get('reason', '')}")[:70]
                 + "\n" + ", ".join(f"{k}={result[k]:.6g}" for k in keys), fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close("all")
    return buf.getvalue()


# ---- a labdev job ---------------------------------------------------------------------------------------------------
V2_TPROC = "qick_processor"


def board(ctx, sim=None):
    """-> (soc, soccfg, is_sim). backend sim: the core mock on the BF5 v2 description (configs/soccfg_snapshot_v2.json),
    answered by `sim` (a callable respond(n_shots, reads_per_shot) or None for zeros); else the setup's qick_box.
    A board on a tProc v1 image is refused; nothing here loads firmware."""
    dev = ctx.device()
    if (dev.get("backend") or {}).get("type") == "sim":
        from .mock import MockQickSocV2, snapshot_soccfg
        soccfg = snapshot_soccfg()
        return MockQickSocV2(soccfg, respond=sim), soccfg, True
    boxes = ctx.instruments.role("qick_box")
    if not boxes:
        raise RuntimeError("the setup has no QICK box instrument (role qick_box)")
    soc, soccfg = boxes[0].board().connect()
    tproc = soccfg["tprocs"][0].get("type")
    if tproc != V2_TPROC:
        raise RuntimeError(f"the board runs a {tproc} image; timelines compile for tProc v2. This job does not load "
                           "firmware: the image is switched by the people who share the board")
    return soc, soccfg, False


def run(ctx, scan: Scan, wiring: dict | None = None, sim=None, soc=None, soccfg=None, compile_kw: dict | None = None,
        extra: dict | None = None) -> dict:
    """Acquire the scan in a labdev job and store one run. -> the result (with `run`, the run id)."""
    if soc is None:
        soc, soccfg, _ = board(ctx, sim=sim)
    if wiring is None:
        wiring = ctx.device().get("mm_hw")
        if not wiring:
            raise RuntimeError("the setup description has no mm_hw (the v2 wiring)")
    stream = None

    def live(z, k, n):
        nonlocal stream
        lv = getattr(ctx, "live", None)
        if not callable(lv):
            return
        sig = z.get(scan.signal)
        if sig is None:
            return
        sig = np.asarray(sig)
        if scan.outer is None or sig.ndim == 1:
            x = np.arange(sig.shape[-1], dtype=float)
            if stream is None:
                stream = lv(scan.name, kind="1d", show=["I", "Q"], xlabel="point", ylabel="ADC")
            v = sig if sig.ndim == 1 else sig[-1]
            stream.replace(x, note=f"{k}/{n}", I=np.real(v), Q=np.imag(v))
        else:
            if stream is None:
                stream = lv(scan.name, kind="2d", yvals=[float(u) for u in scan.outer.values], xlabel="point",
                            ylabel=scan.outer.name)
            stream.row(k - 1, [float(u) for u in np.abs(sig[-1])], x=list(range(sig.shape[-1])))

    prog_cb = getattr(ctx, "progress", None)
    data = acquire(scan, soc, soccfg, wiring, progress=prog_cb if callable(prog_cb) else None, live=live,
                   compile_kw=compile_kw)
    result = analyze(scan, data)
    arr, axes = arrays(data)
    for k, v in (result.get("_arrays") or {}).items():
        arr[k] = np.asarray(v)
    fig = figure(scan, data, result)
    tl0 = next(iter(scan.timelines()))[1]
    cfg = dict(scan=scan.name, params=scan.meta, reps=scan.reps, rounds=scan.rounds, signal=scan.signal,
               timeline=tl0.to_dict(), compile=data.report,
               outer=None if scan.outer is None else dict(name=scan.outer.name, values=list(scan.outer.values)),
               **(extra or {}))
    clean = {k: v for k, v in result.items() if not k.startswith("_")}
    rid = ctx.save(scan.name, arr, clean, cfg=_plain(cfg), title=scan.title or f"{scan.name} (mmlab core)", figure=fig,
                   axes=axes)
    clean["run"] = rid
    return clean


def _plain(x):
    """JSON-safe copy (numpy scalars and arrays to Python)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x
