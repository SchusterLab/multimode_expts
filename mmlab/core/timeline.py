"""The timeline IR: what an experiment plays, in physical units, as data.

    tl = Timeline(play(pi_ge), delay(Sweep(0, 100, 101, "wait")), measure(ro))
    tl = Timeline(play(hpi, frame="q.ge"), delay(wait), play(hpi, frame="q.ge"), measure(ro), frames={"q.ge": 1.0})

Operations (each a frozen dataclass; `Timeline.to_json()` / `Timeline.from_json()` round-trip all but `raw`'s function):

  play(pulse, frame="")    one pulse (mmlab.core.pulse.Pulse) on its line. With a frame, the frame's phase is added.
  delay(t)                 wait until every line and readout is idle, then t more (us). Advances every frame.
  parallel(a, b, ...)      plays and measures that start together; the timeline goes on when the last one ends.
  measure(readout, name)   one readout (mmlab.core.readout.Readout): tone and acquisition window. One read per shot.
  branch(readout, *ops)    feedback: read, then play `ops` only when the qubit reads as excited (I above the readout's
                           threshold). For active reset and heralding. `ops` are plays only (no delay: a frame
                           cannot depend on a measurement result).
  repeat(n, *ops, hw=False)  `ops` n times. hw=False: unrolled. hw=True: one hardware loop (tProc loop) whose body is
                           compiled once; each frame phase in the body must advance by the same amount in every pass
                           (frame detunings over constant waits, frame couplings): pulse k then plays at
                           phase0 + k * advance, an affine sweep on the loop (Floquet trains: the program does not
                           grow with the depth). A hardware body holds plays and constant delays only.
  vz(frame, deg)           virtual Z: add `deg` to a frame's phase.
  raw(fn)                  escape hatch: fn(prog) gets the live qick program while it is built (compile only;
                           the simulator refuses it).

Timing: each operation starts when the one before it has ended on every line and readout (a sequence, as v1's
sync_all after each step). Gaps are explicit `delay`s.

Frames: `Timeline(..., frames={"q.ge": detuning_MHz})`. A frame starts at its first pulse; from then on a delay of t
advances its phase by 360 * detuning * t degrees, and a play in that frame gets this phase added to its own. So a Ramsey with a virtual detuning, a virtual Z
and an echo are correct by construction. Only delays advance frames (not pulse lengths): the phase is that of the
waits, as in the v1 Ramsey. A swept delay makes the frame phase a sweep on the same axis.

Frame coupling: `Timeline(..., couplings={"M1-S4": {"M1-S5": 1.35, "M1-S6": -0.4}})`: after each play in frame
"M1-S4", the phase of frame "M1-S5" goes up by 1.35 deg and that of "M1-S6" by -0.4 deg (a frame may also couple to
itself). This is the Floquet phase matrix and the storage idling phases as data (the device model builds the
dictionaries: `Device.floquet_frames`, `Device.storage_frames`); the compiler and the simulator get the phases from
`lower`, so a pulse train is played against the ledger by construction. A coupling may be a Sweep (the Stark
amplification scans it). A frame named only in `couplings` is declared with detuning 0.

Sweeps: any numeric field of a Pulse, a Readout frequency, a delay, may be a `Sweep` (mmlab.core.pulse). Sweeps with
the same `name` share one hardware loop axis; an unnamed sweep is on axis "sweep". Axes are loops in the order they
first appear (outermost first), inside the repetitions. An outer loop over a list or a peripheral is not a Sweep: it
is labdev's ctx.sweep around several timelines (mmlab.core.run).

`lower(timeline)` resolves frames and repeats into a flat list of primitive steps with affine values (`Lin`); the
compiler and the simulator both read that list, so they cannot disagree about phases.

This module is pure: no qick, no labdev, no `experiments`, no `slab`.
"""
from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Union

import numpy as np

from .pulse import Envelope, Pulse, Sweep
from .readout import Readout

DEFAULT_AXIS = "sweep"


# ---- operations ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Play:
    pulse: Pulse
    frame: str = ""


@dataclass(frozen=True)
class Delay:
    t: float | Sweep


@dataclass(frozen=True)
class Parallel:
    items: tuple


@dataclass(frozen=True)
class Measure:
    readout: Readout
    name: str = "m"


@dataclass(frozen=True)
class Branch:
    readout: Readout
    ops: tuple
    name: str = "branch"
    settle: float | None = None      # us from the end of the window to the decision; None: the compiler's default
    margin: float | None = None


@dataclass(frozen=True)
class Repeat:
    n: int
    ops: tuple
    hw: bool = False


@dataclass(frozen=True)
class VirtualZ:
    frame: str
    phase: float


@dataclass(frozen=True)
class Raw:
    fn: Callable
    name: str = ""


Op = Union[Play, Delay, Parallel, Measure, Branch, Repeat, VirtualZ, Raw]


def _flat(ops) -> tuple:
    out = []
    for o in ops:
        if isinstance(o, Timeline):
            out.extend(o.ops)
        elif isinstance(o, (list, tuple)):
            out.extend(_flat(o))
        elif o is None:
            continue
        else:
            out.append(o)
    return tuple(out)


def _frames_of(ops) -> dict:
    fr: dict = {}
    for o in ops:
        if isinstance(o, Timeline):
            for k, v in o.frames.items():
                if k in fr and fr[k] != v:
                    raise ValueError(f"frame {k!r} has two detunings: {fr[k]} and {v}")
                fr[k] = v
        elif isinstance(o, (list, tuple)):
            for k, v in _frames_of(o).items():
                fr.setdefault(k, v)
    return fr


def _couplings_of(ops) -> dict:
    out: dict = {}
    for o in ops:
        if isinstance(o, Timeline):
            for src, d in o.couplings.items():
                for dst, v in d.items():
                    if out.get(src, {}).get(dst, v) != v:
                        raise ValueError(f"frame coupling {src} -> {dst} has two values")
                    out.setdefault(src, {})[dst] = v
        elif isinstance(o, (list, tuple)):
            for src, d in _couplings_of(o).items():
                for dst, v in d.items():
                    out.setdefault(src, {}).setdefault(dst, v)
    return out


def _keys_of(ops) -> tuple:
    out: list = []
    for o in ops:
        if isinstance(o, Timeline):
            out += o.keys
        elif isinstance(o, (list, tuple)):
            out += _keys_of(o)
    return tuple(out)


def play(pulse: Pulse, frame: str = "") -> Play:
    if not isinstance(pulse, Pulse):
        raise TypeError(f"play() takes a Pulse, got {type(pulse).__name__}")
    return Play(pulse, frame)


def delay(t) -> Delay:
    return Delay(t)


def parallel(*items) -> Parallel:
    items = _flat(items)
    bad = [type(i).__name__ for i in items if not isinstance(i, (Play, Measure))]
    if bad:
        raise TypeError(f"parallel() takes plays and measures, got {bad}")
    return Parallel(items)


def measure(readout: Readout, name: str = "m") -> Measure:
    if not isinstance(readout, Readout):
        raise TypeError(f"measure() takes a Readout (dev.q.readout), got {type(readout).__name__}")
    return Measure(readout, name)


def branch(readout: Readout, *ops, name: str = "branch", settle: float | None = None,
           margin: float | None = None) -> Branch:
    """settle / margin (us): the feedback timing (dev.q.active_reset.settle / .margin); None: the compiler's."""
    ops = _flat(ops)
    bad = [type(o).__name__ for o in ops if not isinstance(o, (Play, Parallel))]
    if bad:
        raise TypeError(f"a branch body holds plays only (a frame cannot depend on a result), got {bad}")
    if not isinstance(readout, Readout):
        raise TypeError(f"branch() takes a Readout (dev.q.readout), got {type(readout).__name__}")
    return Branch(readout, ops, name, None if settle is None else float(settle),
                  None if margin is None else float(margin))


def repeat(n: int, *ops, hw: bool = False) -> Repeat:
    if int(n) != n or n < 0:
        raise ValueError(f"repeat count must be a whole number >= 0, got {n}")
    ops = _flat(ops)
    if hw:
        bad = [type(o).__name__ for o in ops if not isinstance(o, (Play, Delay, Parallel, VirtualZ))]
        bad += [type(i).__name__ for o in ops if isinstance(o, Parallel) for i in o.items if not isinstance(i, Play)]
        if bad:
            raise TypeError(f"a hardware repeat holds plays, delays and virtual Z only (no readout), got {bad}")
    return Repeat(int(n), ops, bool(hw))


def vz(frame: str, phase: float) -> VirtualZ:
    return VirtualZ(frame, float(phase))


def raw(fn: Callable, name: str = "") -> Raw:
    return Raw(fn, name or getattr(fn, "__name__", "raw"))


class Timeline:
    """A sequence of operations with the frames' detunings (MHz). Nested timelines and lists are spliced in.
    `keys`: configuration keys the timeline was built from that no pulse or readout carries (a wait such as
    M1:revival_time); `reads()` gives them with the keys of every pulse and readout."""

    def __init__(self, *ops, frames: dict | None = None, name: str = "", keys=(), couplings: dict | None = None):
        self.ops = _flat(ops)
        self.couplings = _couplings_of(ops)
        for src, d in (couplings or {}).items():
            for dst, v in d.items():
                self.couplings.setdefault(src, {})[dst] = v if isinstance(v, Sweep) else float(v)
        self.frames = {**_frames_of(ops), **{k: float(v) for k, v in (frames or {}).items()}}
        for src, d in self.couplings.items():
            for f in (src, *d):
                self.frames.setdefault(f, 0.0)
        self.name = name
        self.keys = tuple(dict.fromkeys((*_keys_of(ops), *keys)))

    def reads(self) -> tuple:
        """Every configuration key this timeline was built from (pulses, readouts, `keys`), in first-use order."""
        out: list = []

        def walk(ops):
            for o in ops:
                if isinstance(o, Play):
                    out.extend(o.pulse.reads)
                elif isinstance(o, (Measure, Branch)):
                    out.extend(o.readout.reads)
                    if isinstance(o, Branch):
                        walk(o.ops)
                elif isinstance(o, (Parallel, Repeat)):
                    walk(o.items if isinstance(o, Parallel) else o.ops)
        walk(self.ops)
        return tuple(dict.fromkeys((*out, *self.keys)))

    def __iter__(self):
        return iter(self.ops)

    def __len__(self):
        return len(self.ops)

    def __eq__(self, other):
        return isinstance(other, Timeline) and self.ops == other.ops and self.frames == other.frames and \
            self.couplings == other.couplings

    def __repr__(self):
        return f"Timeline({len(self.ops)} ops, frames={self.frames}{', ' + self.name if self.name else ''})"

    # ---- JSON ----------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = dict(name=self.name, frames=self.frames, ops=[_op_to(o) for o in self.ops])
        if self.keys:
            d["keys"] = list(self.keys)
        if self.couplings:
            d["couplings"] = {src: {dst: _val_to(v) for dst, v in dd.items()} for src, dd in self.couplings.items()}
        return d

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **kw)

    @classmethod
    def from_dict(cls, d: dict) -> Timeline:
        return cls(*[_op_from(o) for o in d["ops"]], frames=d.get("frames") or {}, name=d.get("name", ""),
                   keys=tuple(d.get("keys", ())),
                   couplings={src: {dst: _val_from(v) for dst, v in dd.items()}
                              for src, dd in (d.get("couplings") or {}).items()})

    @classmethod
    def from_json(cls, s: str) -> Timeline:
        return cls.from_dict(json.loads(s))


def _val_to(v):
    if isinstance(v, Sweep):
        return {"sweep": [v.start, v.stop, v.n, v.name]}
    return float(v)


def _val_from(v):
    if isinstance(v, dict):
        a, b, n, name = v["sweep"]
        return Sweep(a, b, int(n), name)
    return float(v)


def _pulse_to(p: Pulse) -> dict:
    return dict(line=p.line, freq=_val_to(p.freq), gain=_val_to(p.gain), length=_val_to(p.length),
                envelope=dict(kind=p.envelope.kind, sigma=p.envelope.sigma, waveform=p.envelope.waveform),
                phase=_val_to(p.phase), name=p.name, reads=list(p.reads))


def _pulse_from(d: dict) -> Pulse:
    return Pulse(d["line"], _val_from(d["freq"]), _val_from(d["gain"]), _val_from(d["length"]),
                 Envelope(**d["envelope"]), _val_from(d["phase"]), d.get("name", ""), tuple(d.get("reads", ())))


def _ro_to(r: Readout) -> dict:
    return {k: (_val_to(v) if k == "freq" else v) for k, v in r.__dict__.items()}


def _ro_from(d: dict) -> Readout:
    return Readout(**{k: (_val_from(v) if k == "freq" else v) for k, v in d.items()})


def _op_to(o) -> dict:
    if isinstance(o, Play):
        return dict(op="play", pulse=_pulse_to(o.pulse), frame=o.frame)
    if isinstance(o, Delay):
        return dict(op="delay", t=_val_to(o.t))
    if isinstance(o, Parallel):
        return dict(op="parallel", items=[_op_to(i) for i in o.items])
    if isinstance(o, Measure):
        return dict(op="measure", readout=_ro_to(o.readout), name=o.name)
    if isinstance(o, Branch):
        return dict(op="branch", readout=_ro_to(o.readout), ops=[_op_to(i) for i in o.ops], name=o.name,
                    settle=o.settle, margin=o.margin)
    if isinstance(o, Repeat):
        return dict(op="repeat", n=o.n, ops=[_op_to(i) for i in o.ops], hw=o.hw)
    if isinstance(o, VirtualZ):
        return dict(op="vz", frame=o.frame, phase=o.phase)
    if isinstance(o, Raw):
        return dict(op="raw", fn=f"{o.fn.__module__}:{o.fn.__qualname__}", name=o.name)
    raise TypeError(f"not a timeline operation: {o!r}")


def _op_from(d: dict):
    k = d["op"]
    if k == "play":
        return Play(_pulse_from(d["pulse"]), d.get("frame", ""))
    if k == "delay":
        return Delay(_val_from(d["t"]))
    if k == "parallel":
        return Parallel(tuple(_op_from(i) for i in d["items"]))
    if k == "measure":
        return Measure(_ro_from(d["readout"]), d.get("name", "m"))
    if k == "branch":
        return Branch(_ro_from(d["readout"]), tuple(_op_from(i) for i in d["ops"]), d.get("name", "branch"),
                      d.get("settle"), d.get("margin"))
    if k == "repeat":
        return Repeat(int(d["n"]), tuple(_op_from(i) for i in d["ops"]), bool(d.get("hw", False)))
    if k == "vz":
        return VirtualZ(d["frame"], float(d["phase"]))
    if k == "raw":
        mod, qual = d["fn"].split(":")
        fn: Any = importlib.import_module(mod)
        for part in qual.split("."):
            fn = getattr(fn, part)
        return Raw(fn, d.get("name", ""))
    raise ValueError(f"unknown timeline operation {k!r}")


# ---- affine values ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Lin:
    """An affine value: c + sum over axes of span_a * k_a / (n_a - 1), k_a the loop index of axis a."""
    c: float
    spans: tuple = ()          # ((axis, span), ...), sorted by axis name

    @staticmethod
    def of(v, axes: dict | None = None) -> Lin:
        if isinstance(v, Lin):
            return v
        if isinstance(v, Sweep):
            name = v.name or DEFAULT_AXIS
            if axes is not None:
                if name in axes and axes[name] != v.n:
                    raise ValueError(f"sweep axis {name!r} has {axes[name]} points and {v.n} points")
                axes.setdefault(name, v.n)
            return Lin(float(v.start), ((name, float(v.stop - v.start)),) if v.stop != v.start else ())
        return Lin(float(v))

    @property
    def swept(self) -> bool:
        return bool(self.spans)

    def __add__(self, other) -> Lin:
        o = Lin.of(other)
        d = dict(self.spans)
        for a, s in o.spans:
            d[a] = d.get(a, 0.0) + s
        return Lin(self.c + o.c, tuple(sorted((a, s) for a, s in d.items() if s != 0)))

    __radd__ = __add__

    def __mul__(self, k: float) -> Lin:
        k = float(k)
        return Lin(self.c * k, tuple((a, s * k) for a, s in self.spans if s * k != 0))

    __rmul__ = __mul__

    def __neg__(self) -> Lin:
        return self * -1.0

    def __sub__(self, other) -> Lin:
        return self + (-Lin.of(other))

    def at(self, index: dict, axes: dict) -> float:
        """The value at loop indices {axis: k} (missing axes: k = 0)."""
        return self.c + sum(s * index.get(a, 0) / (axes[a] - 1) for a, s in self.spans)

    def values(self, axis: str, n: int) -> np.ndarray:
        """Along one axis (the others at 0)."""
        s = dict(self.spans).get(axis, 0.0)
        return self.c + s * np.arange(n) / (n - 1)

    def __float__(self):
        if self.spans:
            raise TypeError(f"swept value {self} has no single value")
        return self.c


# ---- lowered steps ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LPulse:
    """A pulse with every numeric field affine and its frame phase folded into `phase`."""
    line: str
    freq: Lin
    gain: Lin
    length: Lin
    phase: Lin
    envelope: Envelope
    name: str = ""
    frame: str = ""


@dataclass(frozen=True)
class LPlay:
    pulse: LPulse


@dataclass(frozen=True)
class LDelay:
    t: Lin


@dataclass(frozen=True)
class LParallel:
    items: tuple             # LPlay / LMeasure


@dataclass(frozen=True)
class LReadout:
    readout: Readout
    freq: Lin


@dataclass(frozen=True)
class LMeasure:
    readout: LReadout
    name: str


@dataclass(frozen=True)
class LBranch:
    readout: LReadout
    ops: tuple               # LPlay / LParallel
    name: str
    settle: float | None = None
    margin: float | None = None


@dataclass(frozen=True)
class LRepeat:
    """A hardware loop: `steps` played `n` times; values in them may be affine on `axis` (the loop index)."""
    n: int
    steps: tuple
    axis: str


@dataclass(frozen=True)
class LRaw:
    fn: Callable
    name: str


@dataclass
class Lowered:
    steps: list
    axes: dict               # {axis: n}, outermost first
    reads: list              # read names, in time order within a shot (unique)
    frames: dict             # {frame: final phase Lin} (for inspection)
    delay_axes: dict = field(default_factory=dict)  # {axis: [Lin, ...]} delays swept along each axis
    inner: dict = field(default_factory=dict)       # {axis: n} of the hardware repeats (not acquisition axes)

    @property
    def all_axes(self) -> dict:
        """Acquisition axes and hardware-repeat axes: what Lin.at needs for any value of the program."""
        return {**self.axes, **self.inner}


def _snap(lin: Lin, axes: dict, quantum: float | None) -> Lin:
    """A swept time with each axis's step rounded to whole multiples of `quantum` (us), as the hardware can play it."""
    if quantum is None or not lin.spans:
        return lin
    spans = []
    for a, s in lin.spans:
        n = axes[a]
        step = s / (n - 1)
        k = int(np.round(step / quantum))
        if k == 0:
            raise ValueError(f"time step {step * 1e3:.3f} ns on axis {a!r} is below half a clock cycle "
                             f"({quantum * 1e3:.3f} ns): the wait would not advance")
        spans.append((a, k * quantum * (n - 1)))
    return Lin(lin.c, tuple(spans))


def snap_pulse_steps(lin: Lin, f_fabric: float, loops: dict) -> Lin:
    """A swept pulse length with its start and step rounded to whole cycles of the generator's fabric clock (MHz): qick
    truncates the step (0.02 us on a 399.36 MHz generator is 7.99 cycles -> 7, 12 % short), rounding keeps it within
    half a cycle of the request; qick rounds the start to whole cycles itself (so the rounding here changes nothing
    it plays). The compiler plays these values and reports them; the simulator plays the same ones."""
    if not lin.spans:
        return lin
    f = float(f_fabric)
    spans = []
    for a, s in lin.spans:
        n = loops[a]
        k = int(round(s / (n - 1) * f))
        if k == 0:
            raise ValueError(f"pulse length step {s / (n - 1) * 1e3:.3f} ns on axis {a!r} is below half a generator "
                             f"cycle ({1e3 / f:.3f} ns)")
        spans.append((a, k * (n - 1) / f))
    return Lin(round(float(lin.c) * f) / f, tuple(spans))


def lower(tl: Timeline, time_quantum: float | None = None) -> Lowered:
    """Flatten repeats, resolve frames and sweeps. `time_quantum` (us, the tProc clock period): swept delays get steps
    that the hardware can play exactly, and frames advance with those steps."""
    axes: dict = {}
    phases: dict = {f: Lin(0.0) for f in tl.frames}
    started: set = set()       # frames run from their first pulse on
    steps: list = []
    reads: list = []
    delay_axes: dict = {}
    inner: dict = {}
    couplings = {src: {dst: Lin.of(v, axes) for dst, v in d.items()} for src, d in tl.couplings.items()}

    def couple(frame: str):
        for dst, v in couplings.get(frame, {}).items():
            phases[dst] = phases[dst] + v

    def name_read(n):
        k, base = 1, n
        while n in reads:
            k += 1
            n = f"{base}{k}"
        reads.append(n)
        return n

    def lp(p: Pulse, frame: str) -> LPulse:
        fields = {k: Lin.of(getattr(p, k), axes) for k in ("freq", "gain", "length", "phase")}
        if frame:
            if frame not in phases:
                raise ValueError(f"play in frame {frame!r}, which the timeline does not declare (frames={tl.frames})")
            fields["phase"] = fields["phase"] + phases[frame]
            started.add(frame)
        if p.envelope.kind == "gauss" and fields["length"].swept:
            raise ValueError(f"pulse {p.name or p.line!r}: a Gaussian's length cannot be swept in hardware (the "
                             "envelope is fixed); use an outer loop (a new timeline per length)")
        return LPulse(p.line, fields["freq"], fields["gain"], fields["length"], fields["phase"], p.envelope, p.name,
                      frame)

    def lr(r: Readout) -> LReadout:
        return LReadout(r, Lin.of(r.freq, axes))

    def walk(ops, out):
        for o in ops:
            if isinstance(o, Play):
                out.append(LPlay(lp(o.pulse, o.frame)))
                couple(o.frame)
            elif isinstance(o, Delay):
                t = _snap(Lin.of(o.t, axes), axes, time_quantum)
                for a, _ in t.spans:
                    delay_axes.setdefault(a, []).append(t)
                for f, det in tl.frames.items():
                    if f in started:
                        phases[f] = phases[f] + t * (360.0 * det)
                out.append(LDelay(t))
            elif isinstance(o, Parallel):
                items = []
                for i in o.items:
                    items.append(LPlay(lp(i.pulse, i.frame)) if isinstance(i, Play)
                                 else LMeasure(lr(i.readout), name_read(i.name)))
                out.append(LParallel(tuple(items)))
                for i in o.items:             # the pulses start together: each takes the phases from before
                    if isinstance(i, Play):
                        couple(i.frame)
            elif isinstance(o, Measure):
                out.append(LMeasure(lr(o.readout), name_read(o.name)))
            elif isinstance(o, Branch):
                body: list = []
                for i in o.ops:
                    if isinstance(i, Play):
                        body.append(LPlay(lp(i.pulse, i.frame)))
                    else:
                        body.append(LParallel(tuple(LPlay(lp(j.pulse, j.frame)) for j in i.items)))
                    for j in ((i,) if isinstance(i, Play) else i.items):
                        if couplings.get(j.frame):
                            raise ValueError(f"branch {o.name!r}: a conditional pulse in frame {j.frame!r} would "
                                             "shift coupled frames by a measurement result")
                out.append(LBranch(lr(o.readout), tuple(body), name_read(o.name), o.settle, o.margin))
            elif isinstance(o, Repeat) and o.hw and o.n > 1:
                out.append(hw_repeat(o))
            elif isinstance(o, Repeat):
                for _ in range(o.n):
                    walk(o.ops, out)
            elif isinstance(o, VirtualZ):
                if o.frame not in phases:
                    raise ValueError(f"vz on frame {o.frame!r}, which the timeline does not declare")
                phases[o.frame] = phases[o.frame] + o.phase
            elif isinstance(o, Raw):
                out.append(LRaw(o.fn, o.name))
            else:
                raise TypeError(f"not a timeline operation: {o!r}")

    def hw_repeat(o: Repeat) -> LRepeat:
        """The body once, its frame phases affine in the loop index: two trial passes give the advance per pass
        (they must agree and must not depend on a sweep), then the real pass with phase0 + k * advance."""
        entry = dict(phases)
        trial: list = []
        walk(o.ops, trial)
        one = dict(phases)
        walk(o.ops, trial)
        adv = {f: one[f] - entry[f] for f in phases}
        played = {i.frame for i in _plays(o.ops)}
        for f in phases:
            if _key_lin(phases[f] - one[f]) != _key_lin(adv[f]):
                raise ValueError(f"hardware repeat: frame {f!r} does not advance by the same phase in every pass "
                                 "(a frame that starts inside the body?): use repeat(..., hw=False)")
            if adv[f].spans and f in played:
                raise ValueError(f"hardware repeat: the phase advance of frame {f!r} per pass depends on a sweep "
                                 f"({adv[f]}) and the body plays in it: use repeat(..., hw=False)")
        axis = f"rep{len(inner)}"
        inner[axis] = o.n
        for f in phases:      # a frame not played in the body needs no per-pass value (its advance may be swept)
            phases[f] = entry[f] + (Lin(0.0, ((axis, adv[f].c * (o.n - 1)),)) if adv[f].c and f in played else 0.0)
        body: list = []
        walk(o.ops, body)
        for f in phases:
            phases[f] = entry[f] + adv[f] * o.n
        return LRepeat(o.n, tuple(body), axis)

    walk(tl.ops, steps)
    return Lowered(steps, axes, reads, phases, delay_axes, inner)


def _plays(ops):
    for o in ops:
        if isinstance(o, Play):
            yield o
        elif isinstance(o, (Parallel, Repeat)):
            yield from _plays(o.items if isinstance(o, Parallel) else o.ops)


def _key_lin(lin: Lin):
    return (round(lin.c, 9), tuple((a, round(s, 9)) for a, s in lin.spans))


def axis_values(low: Lowered, axis: str) -> np.ndarray:
    """The values along an axis: of the first delay swept on it (after snapping) when there is one, else the loop
    index."""
    n = low.axes[axis]
    ds = low.delay_axes.get(axis)
    if ds:
        return ds[0].values(axis, n)
    return np.arange(n, dtype=float)
