"""The typed device model: native labdev values (mmlab/core/keys.py) and the v2 wiring, as frozen objects with pulse
factories. Typed: the qubit `q` (phase 1) and the manipulate modes `M1`, `M2` (phase 2); the other targets are kept as
validated values (`dev.get`).

    dev = Device.from_ctx(ctx)                    # in a labdev job (or Device.from_values(values, wiring))
    dev.q.ge.pi()                                 # Pulse(line="qubit", freq=f_ge, gain=pi_gain, gauss 4 sigma, ...)
    dev.q.ge.hpi(phase=90)                        # the calibrated pi/2 pulse at 90 degrees
    dev.q.ef.pi(gain=Sweep(0, 0.5, 51))           # any field may be overridden, any numeric one by a Sweep
    dev.q.readout.pulse(), dev.q.readout.threshold
    dev.q.active_reset.pi_ge, .settle
    dev.M1.ladder("e1-f1").pi()                   # a rung of the M1 photon ladder (qubit line, chi-dressed frequency)
    dev.M1.sideband(0).pi()                       # f0-g1 on the sideband line (flat_top)
    dev.M1.displace(0.5, phase=90)                # a displacement: |alpha| -> gain through M1:gain_to_alpha
    dev.prep_fock("M1", 2), dev.parity("M1")      # composites: Timelines (mmlab/core/timeline.py)
    dev["M1-S4"].swap.pi(), .swap.hpi(phase=90)   # the M1-S4 swap (flat_top on a flux line)
    dev["M1-S4"].floquet.pulse()                  # the calibrated Floquet pulse (a pi / pi_frac swap)
    dev.prep_storage("S4", "+x")                  # a storage state, prepared through M1
    dev.floquet_frames(["M1-S4", "M1-S5"])        # the Floquet phase matrix as frame coupling (timeline data)
    dev.storage_frames([4, 5])                    # the storage idling frames and phases

Storage frames (phase 3). Two families of frames, as v1 kept two ledgers (experiments/qsim/floquet_phase_frame.py):
  * the Floquet frames, one per pair ("M1-S4"): a Floquet pulse on row B plays in frame B and shifts frame A by
    M1-S<A>:floquet.phase_from.M1-S<B> (A != B: the pulse carries its own phase);
  * the storage frames, one per storage ("S4"): detuning S<k>:idling_freq, and a swap on M1-S<j> (played in frame
    "S<j>") shifts frame S<k> by S<k>:idling_phase.S<j> (the diagonal too).
Both are dictionaries for `Timeline(frames=..., couplings=...)`; the compiler applies them (mmlab/core/timeline.py).

The M1 frames are data here: the qubit frequency with n photons in M1 is the ladder rung g<n>-e<n> (or, where the rung
is not calibrated, f_ge + n chi_ge: `dev.qubit_freq("ge", n=n)`), and M1's own n -> n+1 frequency is freq + n kerr
(`dev.M1.freq_at(n)`). A pulse always plays at the frequency of the frame it is built for, so the compiler needs no
frame coupling for M1; the timeline's frames (detuning per frame) work as for the qubit.

Every factory records the keys it read in `Pulse.reads` ("q:qubit.f_ge", ...); an overridden field is not read, so it
is not recorded. `line` is a wiring role (mm_hw: qubit, readout, sideband, manipulate_in, storage_in, flux_low,
flux_high); the generator behind it is `dev.wiring`'s business (the compiler's), never a pulse's.

Units as everywhere in mmlab/core: MHz, us, degrees, gain as a fraction of full scale.

Pure: no labdev, no qick, no v1 code.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from . import keys as K
from .pulse import CONST, Envelope, Pulse, Sweep, Value
from .readout import Readout
from .timeline import Timeline, delay, play

GAUSS_SIGMAS = 4.0            # a gauss pulse is 4 sigma long (the port's `_named_arb(..., 4, ...)`)
TABLE_GAP = 0.01              # us before and after each pulse of a gate table (v1 custom_pulse)
MODE_LINE = "manipulate_in"   # the wiring role that drives the manipulate modes
SETUP_ROOTS = tuple(sorted({k.pattern.split(".")[0] for k in K.SETUP} | set(K.LEGACY_ROOTS)))


class Missing(KeyError):
    """A factory needs a key the configuration does not hold."""


class NotCalibrated(Missing):
    """The key is there, but its value says 'not calibrated' (a ladder frequency of 0)."""


def _flatten(node, prefix: str = ""):
    if isinstance(node, dict) and node:
        for k, v in node.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif not (isinstance(node, dict) and not node):
        yield prefix, node


def values_of(dev: dict) -> dict:
    """labdev's `ctx.device()` (the setup description with the values nested by their dots) -> the flat form
    {target: {key: value}}. Per-target values sit under the description's `targets_key`; values of target "" sit at
    the top level next to the physical setup, so only the roots the "" schema uses (and the legacy `mm`, `hw`) are
    taken from there."""
    tkey = dev.get("targets_key", "targets")
    out = {str(t): dict(_flatten(sub)) for t, sub in (dev.get(tkey) or {}).items() if isinstance(sub, dict)}
    out[""] = {k: v for root in SETUP_ROOTS if root in dev for k, v in _flatten({root: dev[root]})}
    return out


def is_native(values: dict) -> bool:
    """Does this configuration hold native keys ("":mmlab.schema)? `values` flat or as ctx.device() gives it."""
    setup = values.get("")
    if isinstance(setup, dict):
        return setup.get("mmlab.schema") == K.SCHEMA_NAME
    top = values.get("mmlab")
    return isinstance(top, dict) and top.get("schema") == K.SCHEMA_NAME


# ---- wiring --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Line:
    """One output role of the wiring: the generator and Nyquist zone behind it (None: no port on this image)."""
    role: str
    gen: int | None
    nqz: int | None


def _first(v):
    return v[0] if isinstance(v, (list, tuple)) and v else (None if isinstance(v, (list, tuple)) else v)


@dataclass(frozen=True)
class Wiring:
    """The setup's v2 wiring (`mm_hw` in the setup description): lines by role and the readout input."""
    lines: Mapping[str, Line]
    adc: int | None = None

    @classmethod
    def from_mm_hw(cls, mm_hw: dict | None) -> Wiring:
        mm_hw = mm_hw or {}
        lines = {}
        for role, d in (mm_hw.get("dacs") or {}).items():
            if role not in K.LINES:
                raise ValueError(f"wiring role {role!r} is not a known line {K.LINES}")
            lines[role] = Line(role, _first(d.get("ch")), _first(d.get("nyquist")))
        adc = _first(((mm_hw.get("adcs") or {}).get("readout") or {}).get("ch"))
        return cls(MappingProxyType(lines), adc)

    def line(self, role: str) -> Line:
        try:
            return self.lines[role]
        except KeyError:
            raise KeyError(f"the wiring has no {role!r} line (roles: {sorted(self.lines)})") from None


# ---- reading values with a record ----------------------------------------------------------------------------------
class _Reader:
    """Values of one target; `get` returns a value and notes `target:key` in `reads`."""

    def __init__(self, target: str, values: Mapping[str, Any]):
        self.target, self.values, self.reads = target, values, []

    def name(self, key: str) -> str:
        return f"{self.target}:{key}"

    def get(self, key: str, default=None, required: bool = True):
        if key in self.values and self.values[key] is not None:
            self.reads.append(self.name(key))
            return self.values[key]
        spec_default = K.spec(self.target, key).default
        if spec_default is not None:
            return spec_default
        if default is not None or not required:
            return default
        raise Missing(f"{self.name(key)} is not set in this configuration")


# ---- the qubit -----------------------------------------------------------------------------------------------------
_PULSE_FIELDS = ("freq", "gain", "length", "phase", "sigma", "shape", "name")


@dataclass(frozen=True)
class Transition:
    """A qubit transition (`ge`, `ef`) with its calibrated pi and pi/2 pulses."""
    target: str
    name: str
    line: str
    freq_key: str
    pulses: Mapping[str, str]          # "pi" / "hpi" -> key stem ("pi", "hpi_ef", ...)
    values: Mapping[str, Any] = field(repr=False)

    @property
    def freq(self) -> float:
        return _Reader(self.target, self.values).get(self.freq_key)

    def _pulse(self, which: str, phase: Value = 0.0, **over) -> Pulse:
        bad = set(over) - set(_PULSE_FIELDS)
        if bad:
            raise TypeError(f"{self.target}.{self.name}.{which}(): unknown override(s) {sorted(bad)}; "
                            f"fields: {_PULSE_FIELDS}")
        r = _Reader(self.target, self.values)
        stem = f"qubit.{self.pulses[which]}"
        shape = over["shape"] if "shape" in over else r.get(f"{stem}_shape", "gauss")
        freq = over["freq"] if "freq" in over else r.get(self.freq_key)
        gain = over["gain"] if "gain" in over else r.get(f"{stem}_gain")
        if shape == "const":
            env = CONST
        else:
            sigma = over["sigma"] if "sigma" in over else r.get(f"{stem}_sigma")
            if isinstance(sigma, Sweep):
                raise TypeError("sigma is a waveform property: it cannot be a hardware sweep (use ctx.sweep)")
            env = Envelope(shape, sigma=float(sigma))
        if "length" in over:
            length = over["length"]
        elif shape == "gauss":
            length = GAUSS_SIGMAS * env.sigma
        else:
            length = r.get(f"{stem}_flat")
        return Pulse(line=self.line, freq=freq, gain=gain, length=length, envelope=env, phase=phase,
                     name=over.get("name", f"{self.target}.{self.name}.{which}"), reads=tuple(dict.fromkeys(r.reads)))

    def pi(self, **over) -> Pulse:
        """The calibrated pi pulse; keyword overrides for freq, gain, length, phase, sigma, shape, name."""
        return self._pulse("pi", **over)

    def hpi(self, phase: Value = 0.0, **over) -> Pulse:
        """The calibrated pi/2 pulse at `phase` (deg); the same overrides as pi()."""
        return self._pulse("hpi", phase=phase, **over)

    def slow_pi(self, **over) -> Pulse:
        """The slow (photon-number selective) pi pulse of this transition (q:qubit.slow_pi_*; ge only)."""
        if "slow_pi" not in self.pulses:
            raise Missing(f"{self.target}.{self.name} has no slow pi pulse")
        return self._pulse("slow_pi", **over)


@dataclass(frozen=True)
class ActiveReset:
    """What the feedback reset of the qubit uses: the readout and its threshold, the ge and ef pi pulses, the
    feedback timing (us)."""
    readout: Readout
    threshold: float
    pi_ge: Pulse
    pi_ef: Pulse
    settle: float
    margin: float
    wait: float
    reads: tuple[str, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class Qubit:
    target: str
    values: Mapping[str, Any] = field(repr=False)

    def _get(self, key, required=True):
        return _Reader(self.target, self.values).get(key, required=required)

    @property
    def f_ge(self) -> float:
        return self._get("qubit.f_ge")

    @property
    def f_ef(self) -> float:
        return self._get("qubit.f_ef")

    @property
    def T1(self) -> float | None:
        return self._get("qubit.T1", required=False)

    @property
    def ge(self) -> Transition:
        return Transition(self.target, "ge", "qubit", "qubit.f_ge",
                          MappingProxyType({"pi": "pi", "hpi": "hpi", "slow_pi": "slow_pi"}), self.values)

    @property
    def ef(self) -> Transition:
        return Transition(self.target, "ef", "qubit", "qubit.f_ef",
                          MappingProxyType({"pi": "pi_ef", "hpi": "hpi_ef"}), self.values)

    @property
    def readout(self) -> Readout:
        r = _Reader(self.target, self.values)
        ro = Readout(freq=r.get("readout.freq"), gain=r.get("readout.gain"), length=r.get("readout.length"),
                     trig_offset=r.get("readout.trig_offset"), phase=r.get("readout.phase", 0.0),
                     threshold=r.get("readout.threshold", required=False),
                     relax_delay=r.get("readout.relax_delay", required=False),
                     Ig=r.get("readout.Ig", required=False), Ie=r.get("readout.Ie", required=False))
        return Readout(**{**ro.__dict__, "reads": tuple(dict.fromkeys(r.reads))})

    @property
    def active_reset(self) -> ActiveReset:
        r = _Reader(self.target, self.values)
        ro = self.readout
        threshold = r.get("readout.threshold")
        settle, margin, wait = (r.get(f"active_reset.{k}") for k in ("settle", "margin", "wait"))
        pi_ge, pi_ef = self.ge.pi(), self.ef.pi()
        reads = tuple(dict.fromkeys([*ro.reads, *r.reads, *pi_ge.reads, *pi_ef.reads]))
        return ActiveReset(ro, threshold, pi_ge, pi_ef, settle, margin, wait, reads)


# ---- the manipulate modes ------------------------------------------------------------------------------------------
_LADDER_RE = re.compile(r"([gef])(\d+)-([gef])(\d+)\Z")
LEGS = {("g", "e"): "ge", ("e", "f"): "ef", ("f", "g"): "sb"}


def ladder_name(name: str) -> tuple[str, int]:
    """'g1-e1' -> ('ge', 1); 'e0-f0' -> ('ef', 0); 'f2-g3' -> ('sb', 2). ValueError for anything else."""
    m = _LADDER_RE.match(name)
    leg = LEGS.get((m.group(1), m.group(3))) if m else None
    if leg is None or int(m.group(4)) != int(m.group(2)) + (leg == "sb"):
        raise ValueError(f"{name!r} is not a ladder transition (g<n>-e<n>, e<n>-f<n>, f<n>-g<n+1>)")
    return leg, int(m.group(2))


@dataclass(frozen=True)
class LadderTransition:
    """One rung of a mode's photon ladder: g<n>-e<n> and e<n>-f<n> drive the qubit with n photons in the mode (on the
    qubit line, at the chi-dressed frequency), f<n>-g<n+1> is the sideband that moves the qubit's f into a photon (on
    the sideband line). Keys `<mode>:ladder.<name>.<pi|hpi>.<freq|gain|length|sigma|shape>`."""
    target: str
    name: str
    values: Mapping[str, Any] = field(repr=False)

    @property
    def leg(self) -> str:
        return ladder_name(self.name)[0]

    @property
    def n(self) -> int:
        return ladder_name(self.name)[1]

    @property
    def line(self) -> str:
        return "sideband" if self.leg == "sb" else "qubit"

    @property
    def freq(self) -> float:
        return self._freq(_Reader(self.target, self.values), "pi")

    def _freq(self, r: _Reader, which: str) -> float:
        f = r.get(f"ladder.{self.name}.{which}.freq")
        if f == 0:
            raise NotCalibrated(f"{self.target}:ladder.{self.name}.{which}.freq is 0 (not calibrated)")
        return f

    def _pulse(self, which: str, phase: Value = 0.0, **over) -> Pulse:
        bad = set(over) - set(_PULSE_FIELDS)
        if bad:
            raise TypeError(f"{self.target}.ladder({self.name!r}).{which}(): unknown override(s) {sorted(bad)}; "
                            f"fields: {_PULSE_FIELDS}")
        r = _Reader(self.target, self.values)
        stem = f"ladder.{self.name}.{which}"
        shape = over["shape"] if "shape" in over else r.get(f"{stem}.shape", "gauss")
        freq = over["freq"] if "freq" in over else self._freq(r, which)
        gain = over["gain"] if "gain" in over else r.get(f"{stem}.gain")
        if shape == "const":
            env = CONST
        else:
            sigma = over["sigma"] if "sigma" in over else r.get(f"{stem}.sigma")
            if isinstance(sigma, Sweep):
                raise TypeError("sigma is a waveform property: it cannot be a hardware sweep (use ctx.sweep)")
            env = Envelope(shape, sigma=float(sigma))
        if "length" in over:
            length = over["length"]
        elif shape == "gauss":
            length = GAUSS_SIGMAS * env.sigma
        else:
            length = r.get(f"{stem}.length")
        return Pulse(line=self.line, freq=freq, gain=gain, length=length, envelope=env, phase=phase,
                     name=over.get("name", f"{self.target}.{self.name}.{which}"), reads=tuple(dict.fromkeys(r.reads)))

    def pi(self, **over) -> Pulse:
        """The calibrated pi pulse of this rung; overrides as Transition.pi()."""
        return self._pulse("pi", **over)

    def hpi(self, phase: Value = 0.0, **over) -> Pulse:
        """The calibrated pi/2 pulse at `phase` (deg). Only g0-e0 is calibrated on bf5 (autocal HPI_RUNGS); a 0
        frequency raises NotCalibrated."""
        return self._pulse("hpi", phase=phase, **over)


@dataclass(frozen=True)
class Mode:
    """A manipulate mode (M1, M2): its frequency, the dispersive and Kerr shifts, parity timing, displacement scale,
    and the photon ladder."""
    target: str
    values: Mapping[str, Any] = field(repr=False)

    def _get(self, key, required=True):
        return _Reader(self.target, self.values).get(key, required=required)

    freq = property(lambda self: self._get("freq"), doc="MHz, empty mode, qubit in g")
    chi_ge = property(lambda self: self._get("chi_ge"), doc="MHz per photon, qubit g-e")
    chi_ef = property(lambda self: self._get("chi_ef"), doc="MHz per photon, qubit e-f")
    kerr = property(lambda self: self._get("kerr"), doc="MHz per photon, the mode's own n -> n+1 frequency")
    revival_time = property(lambda self: self._get("revival_time"), doc="us, the parity wait")
    revival_time_fast = property(lambda self: self._get("revival_time_fast"), doc="us, the fast parity wait")
    revival_stark_shift = property(lambda self: self._get("revival_stark_shift"), doc="MHz, fast parity Stark shift")
    gain_to_alpha = property(lambda self: self._get("gain_to_alpha"), doc="|alpha| per unit gain")
    alpha_scale = property(lambda self: self._get("alpha_scale"), doc="parity contrast")
    displace_sigma = property(lambda self: self._get("displace_sigma"), doc="us")

    def freq_at(self, n: int) -> float:
        """The mode's n -> n+1 frequency with the qubit in g: freq + n kerr (the Kerr frame)."""
        return self.freq + int(n) * self.kerr

    def ladder(self, name: str) -> LadderTransition:
        ladder_name(name)
        return LadderTransition(self.target, name, self.values)

    def rung(self, leg: str, n: int) -> LadderTransition:
        """leg 'ge', 'ef' or 'sb' with n photons in the mode."""
        names = {"ge": f"g{n}-e{n}", "ef": f"e{n}-f{n}", "sb": f"f{n}-g{n + 1}"}
        if leg not in names:
            raise ValueError(f"leg must be 'ge', 'ef' or 'sb', got {leg!r}")
        return self.ladder(names[leg])

    def sideband(self, n: int = 0) -> LadderTransition:
        """f<n>-g<n+1>: the qubit's f moves into a photon of the mode (sideband line)."""
        return self.ladder(f"f{int(n)}-g{int(n) + 1}")

    def displace(self, alpha: Value, phase: Value = 0.0, **over) -> Pulse:
        """A displacement of the mode by |alpha| (a Sweep of alpha gives a gain sweep) at `phase` (deg): a Gaussian of
        displace_sigma, 4 sigma long, at the mode frequency, gain = alpha / gain_to_alpha (refused above full scale).
        Overrides: freq, gain (then alpha is not used), length, sigma (the gain then follows the area: x
        displace_sigma / sigma), name."""
        bad = set(over) - {"freq", "gain", "length", "sigma", "name"}
        if bad:
            raise TypeError(f"{self.target}.displace(): unknown override(s) {sorted(bad)}")
        r = _Reader(self.target, self.values)
        freq = over["freq"] if "freq" in over else r.get("freq")
        sigma = over["sigma"] if "sigma" in over else r.get("displace_sigma")
        if "gain" in over:
            gain = over["gain"]
        else:
            g2a = r.get("gain_to_alpha")
            if not g2a:
                raise NotCalibrated(f"{self.target}:gain_to_alpha is 0")
            if "sigma" in over:            # alpha ~ gain x area, and a 4-sigma Gaussian's area ~ sigma
                g2a = g2a * float(sigma) / r.get("displace_sigma")
            gain = (Sweep(alpha.start / g2a, alpha.stop / g2a, alpha.n, alpha.name) if isinstance(alpha, Sweep)
                    else float(alpha) / g2a)
        top = max(abs(gain.start), abs(gain.stop)) if isinstance(gain, Sweep) else abs(gain)
        if top > 1.0:
            raise ValueError(f"{self.target}.displace: gain {top:.4g} is above full scale (alpha {alpha} at "
                             f"gain_to_alpha {r.values.get('gain_to_alpha')})")
        length = over.get("length", GAUSS_SIGMAS * float(sigma))
        return Pulse(line=MODE_LINE, freq=freq, gain=gain, length=length, envelope=Envelope("gauss", sigma=float(sigma)),
                     phase=phase, name=over.get("name", f"{self.target}.displace"), reads=tuple(dict.fromkeys(r.reads)))


# ---- the storage modes and the M1-S<k> pairs ------------------------------------------------------------------------
FLUX_HIGH_MHZ = 1800.0        # wiring rule: a flux pulse below this frequency goes on flux_low, else flux_high
FLOQUET_SHAPES = {"preload_flattop": "preload_flattop", "flat_top": "flat_top", "gauss": "gauss", "gaussian": "gauss",
                  "arb": "gauss"}


def flux_line(freq) -> str:
    """The flux line (wiring role) of a pulse at `freq` MHz (v1 prepulse_creator2.storage and qsim: < 1800 MHz on
    flux_low). A Sweep goes by its start."""
    f = freq.start if isinstance(freq, Sweep) else float(freq)
    return "flux_low" if f < FLUX_HIGH_MHZ else "flux_high"


def pair_name(stor) -> str:
    """4, 'S4' or 'M1-S4' -> 'M1-S4'."""
    if isinstance(stor, int):
        return f"M1-S{stor}"
    s = str(stor)
    if re.fullmatch(r"S\d+", s):
        return f"M1-{s}"
    if re.fullmatch(r"M\d+-S\d+", s):
        return s
    raise ValueError(f"{stor!r} is not a storage (4, 'S4') or a pair ('M1-S4')")


def stor_name(stor) -> str:
    """4, 'S4' or 'M1-S4' -> 'S4'."""
    return pair_name(stor).split("-")[1]


@dataclass(frozen=True)
class Swap:
    """The M1-S<k> swap (beam splitter through the coupler): a flat_top on a flux line, plateau swap.pi (full swap)
    or swap.hpi (half), gain swap.gain, ramps of swap.ramp_sigma (not set: "":storage.ramp_sigma, as v1)."""
    target: str
    values: Mapping[str, Any] = field(repr=False)
    setup: Mapping[str, Any] = field(repr=False)

    @property
    def freq(self) -> float:
        return _Reader(self.target, self.values).get("swap.freq")

    @property
    def gain(self) -> float:
        return _Reader(self.target, self.values).get("swap.gain")

    @property
    def frame(self) -> str:
        """The storage frame this swap plays in ("S4")."""
        return stor_name(self.target)

    def _pulse(self, which: str, phase: Value = 0.0, **over) -> Pulse:
        bad = set(over) - set(_PULSE_FIELDS) - {"line"}
        if bad:
            raise TypeError(f"{self.target}.swap.{which}(): unknown override(s) {sorted(bad)}; fields: {_PULSE_FIELDS}")
        r = _Reader(self.target, self.values)
        rs = _Reader("", self.setup)
        freq = over["freq"] if "freq" in over else r.get("swap.freq")
        gain = over["gain"] if "gain" in over else r.get("swap.gain")
        length = over["length"] if "length" in over else r.get(f"swap.{which}")
        if "sigma" in over:
            sigma = over["sigma"]
        else:
            sigma = r.get("swap.ramp_sigma", required=False)
            if sigma is None:
                sigma = rs.get("storage.ramp_sigma")
        if isinstance(sigma, Sweep):
            raise TypeError("sigma is a waveform property: it cannot be a hardware sweep (use ctx.sweep)")
        shape = over.get("shape", "flat_top")
        env = CONST if shape == "const" else Envelope(shape, sigma=float(sigma))
        if not isinstance(length, Sweep) and float(length) <= 0 and "length" not in over:
            raise NotCalibrated(f"{self.target}:swap.{which} is {length} (not calibrated)")
        return Pulse(line=over.get("line", flux_line(freq)), freq=freq, gain=gain, length=length, envelope=env,
                     phase=phase, name=over.get("name", f"{self.target}.swap.{which}"),
                     reads=tuple(dict.fromkeys([*r.reads, *rs.reads])))

    def pi(self, phase: Value = 0.0, **over) -> Pulse:
        """The full swap (M1 photon <-> storage photon); overrides freq, gain, length, sigma, shape, line, name."""
        return self._pulse("pi", phase=phase, **over)

    def hpi(self, phase: Value = 0.0, **over) -> Pulse:
        """The half swap (plateau swap.hpi)."""
        return self._pulse("hpi", phase=phase, **over)


@dataclass(frozen=True)
class Floquet:
    """The Floquet (Trotter) pulse of an M1-S<k> pair: a pi / pi_frac swap at floquet.freq and floquet.gain, the
    envelope of floquet.waveform (preload_flattop: ramps of floquet.ramp_sigma, 6 sigma in all, plateau
    floquet.length; gauss: floquet.gauss_sigma, gauss_n_sigma long; flat_top: ramps of floquet.ramp_sigma)."""
    target: str
    values: Mapping[str, Any] = field(repr=False)

    def _get(self, key, required=True):
        return _Reader(self.target, self.values).get(key, required=required)

    pi_frac = property(lambda self: int(self._get("floquet.pi_frac")), doc="Floquet pulses per full swap")
    freq = property(lambda self: self._get("floquet.freq"), doc="MHz")
    gain = property(lambda self: self._get("floquet.gain"), doc="fraction of full scale")

    @property
    def frame(self) -> str:
        """The Floquet frame this pulse plays in (the pair's name)."""
        return self.target

    def pulse(self, frac: float | None = None, phase: Value = 0.0, **over) -> Pulse:
        """The calibrated pulse (a pi / pi_frac swap). frac: another swap fraction (of a full swap), made by scaling
        the gain (the swap rate is linear in the gain; the resonance moves with the gain squared, so a frac far
        from 1 / pi_frac needs its own frequency: pass freq=). Overrides freq, gain, length, sigma, line, name."""
        bad = set(over) - {"freq", "gain", "length", "sigma", "line", "name"}
        if bad:
            raise TypeError(f"{self.target}.floquet.pulse(): unknown override(s) {sorted(bad)}")
        r = _Reader(self.target, self.values)
        freq = over["freq"] if "freq" in over else r.get("floquet.freq")
        if "gain" in over:
            gain = over["gain"]
        else:
            gain = r.get("floquet.gain")
            if frac is not None:
                gain = gain * float(frac) * int(r.get("floquet.pi_frac"))
                if abs(gain) > 1.0:
                    raise ValueError(f"{self.target}.floquet.pulse(frac={frac}): gain {gain:.4g} above full scale")
        wf = FLOQUET_SHAPES.get(r.get("floquet.waveform", "flat_top"), "flat_top")
        if wf == "gauss":
            sigma = over.get("sigma", r.get("floquet.gauss_sigma"))
            length = over.get("length", float(sigma) * r.get("floquet.gauss_n_sigma"))
        else:
            sigma = over.get("sigma", r.get("floquet.ramp_sigma"))
            length = over["length"] if "length" in over else r.get("floquet.length")
        return Pulse(line=over.get("line", flux_line(freq)), freq=freq, gain=gain, length=length,
                     envelope=Envelope(wf, sigma=float(sigma)), phase=phase,
                     name=over.get("name", f"{self.target}.floquet"), reads=tuple(dict.fromkeys(r.reads)))

    def phase_from(self, row: str) -> float:
        """deg: the phase this pair's frame takes from one Floquet pulse on `row` (the phase matrix)."""
        return self._get(f"floquet.phase_from.{pair_name(row)}")


@dataclass(frozen=True)
class Pair:
    """An M1-S<k> pair (a row of the v1 swap tables): its swap and its Floquet pulse."""
    target: str
    values: Mapping[str, Any] = field(repr=False)
    setup: Mapping[str, Any] = field(repr=False)

    @property
    def swap(self) -> Swap:
        return Swap(self.target, self.values, self.setup)

    @property
    def floquet(self) -> Floquet:
        return Floquet(self.target, self.values)

    @property
    def storage(self) -> str:
        return stor_name(self.target)


@dataclass(frozen=True)
class Storage:
    """A storage mode S<k>: its frequency (optional), idling frame rate and idling phases."""
    target: str
    values: Mapping[str, Any] = field(repr=False)

    def _get(self, key, required=True):
        return _Reader(self.target, self.values).get(key, required=required)

    freq = property(lambda self: self._get("freq"), doc="MHz (optional key)")
    idling_freq = property(lambda self: self._get("idling_freq"), doc="MHz: the frame rate while idle")

    def idling_phase(self, of) -> float:
        """deg: the phase this storage takes from one swap on M1-<of> (of: 4, 'S4' or 'M1-S4')."""
        return self._get(f"idling_phase.{stor_name(of)}")


# ---- the device ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Device:
    """Frozen, validated values per target plus the wiring. `q` is the typed qubit; `get` reads any target."""
    values: Mapping[str, Mapping[str, Any]] = field(repr=False)
    wiring: Wiring
    unknown: tuple[str, ...] = ()

    @classmethod
    def from_values(cls, values: dict, wiring: dict | Wiring | None = None, strict: bool = False) -> Device:
        """`values` {target: {key: value}} (labdev's configuration document; legacy `mm.*` keys are ignored),
        `wiring` the setup's mm_hw. Every known key is validated (ValueError on a bad value); unknown keys are kept
        out and listed in `unknown` (strict=True: KeyError)."""
        good, unknown = K.validate(values)
        if strict and unknown:
            raise KeyError(f"keys not in the schema: {unknown}")
        frozen = MappingProxyType({t: MappingProxyType(dict(kv)) for t, kv in good.items()})
        w = wiring if isinstance(wiring, Wiring) else Wiring.from_mm_hw(wiring)
        return cls(frozen, w, tuple(unknown))

    @classmethod
    def from_ctx(cls, ctx, strict: bool = False) -> Device:
        dev = ctx.device()
        return cls.from_values(values_of(dev), dev.get("mm_hw"), strict=strict)

    @property
    def q(self) -> Qubit:
        return Qubit("q", self.values.get("q", MappingProxyType({})))

    def mode(self, name: str) -> Mode:
        if K.kind(name) != "mode":
            raise KeyError(f"{name!r} is not a manipulate mode (M1, M2)")
        return Mode(name, self.values.get(name, MappingProxyType({})))

    @property
    def M1(self) -> Mode:
        return self.mode("M1")

    @property
    def M2(self) -> Mode:
        return self.mode("M2")

    def pair(self, name) -> Pair:
        """An M1-S<k> pair: 4, 'S4' or 'M1-S4'."""
        p = pair_name(name)
        return Pair(p, self.values.get(p, MappingProxyType({})), self.values.get("", MappingProxyType({})))

    def storage(self, name) -> Storage:
        """A storage mode: 4, 'S4' or 'M1-S4'."""
        st = stor_name(name)
        return Storage(st, self.values.get(st, MappingProxyType({})))

    def __getitem__(self, name: str):
        """dev["q"], dev["M1"], dev["S4"], dev["M1-S4"]."""
        k = K.kind(name)
        if k == "qubit":
            return self.q
        if k == "mode":
            return self.mode(name)
        if k == "storage":
            return self.storage(name)
        if k == "row" and re.fullmatch(r"M1-S\d+", name):
            return self.pair(name)
        raise KeyError(f"{name!r}: dev[...] takes q, M1, M2, S<k>, M1-S<k>")

    # ---- the storage frames as data --------------------------------------------------------------------------------
    def floquet_frames(self, rows) -> dict:
        """The Floquet phase matrix of `rows` (4, 'S4' or 'M1-S4') as timeline frame coupling: {"frames": {row: 0},
        "couplings": {B: {A: M1-S<A>:floquet.phase_from.M1-S<B>}}} for A != B (a missing entry is 0, as v1's
        dataset read an empty cell). Use as Timeline(..., **dev.floquet_frames(rows))."""
        names = [pair_name(r) for r in rows]
        couplings = {b: {a: float(self.get(a, f"floquet.phase_from.{b}", 0.0) or 0.0) for a in names if a != b}
                     for b in names}
        return dict(frames={n: 0.0 for n in names}, couplings=couplings)

    def storage_frames(self, stors) -> dict:
        """The storage idling frames of `stors` as timeline data: {"frames": {S<k>: S<k>:idling_freq}, "couplings":
        {S<j>: {S<k>: S<k>:idling_phase.S<j>}}} (a swap played in frame S<j> shifts every storage frame, the diagonal
        too). Missing values are 0."""
        names = [stor_name(s) for s in stors]
        frames = {n: float(self.get(n, "idling_freq", 0.0) or 0.0) for n in names}
        couplings = {j: {k: float(self.get(k, f"idling_phase.{j}", 0.0) or 0.0) for k in names} for j in names}
        return dict(frames=frames, couplings=couplings)

    # ---- the M1 frames as data -------------------------------------------------------------------------------------
    def qubit_freq(self, leg: str = "ge", n: int = 0, mode: str = "M1") -> float:
        """The qubit's g-e (leg 'ge') or e-f ('ef') frequency with n photons in `mode`: the calibrated ladder rung,
        else (rung missing or 0) the bare qubit frequency + n chi of the mode."""
        if leg not in ("ge", "ef"):
            raise ValueError(f"leg must be 'ge' or 'ef', got {leg!r}")
        m = self.mode(mode)
        try:
            return m.rung(leg, n).freq
        except Missing:
            f0 = self.q.f_ge if leg == "ge" else self.q.f_ef
            return f0 + int(n) * (m.chi_ge if leg == "ge" else m.chi_ef)

    # ---- composites ------------------------------------------------------------------------------------------------
    def prep_fock(self, mode: str = "M1", n: int = 1, gap: float = TABLE_GAP) -> Timeline:
        """|n> in the mode from |g, 0>: for each photon k < n, the pi pulses g<k>-e<k>, e<k>-f<k>, f<k>-g<k+1> (v1
        MM_base.prep_man_photon), each with `gap` before and after (v1 custom_pulse). The qubit ends in g."""
        m = self.mode(mode)
        ops = []
        for k in range(int(n)):
            for leg in ("ge", "ef", "sb"):
                ops += [delay(gap), play(m.rung(leg, k).pi()), delay(gap)]
        return Timeline(*ops, name=f"prep_fock_{mode}_{int(n)}")

    def parity(self, mode: str = "M1", second_phase: Value = 0.0, fast: bool = False) -> Timeline:
        """The parity map of the mode onto the qubit: pi/2, wait, pi/2 at `second_phase` (deg). The wait is
        <mode>:revival_time, from the end of the first pi/2 to the start of the second (q:qubit.hpi pulses). fast: the
        M1 ladder g0-e0 pi/2 pulses and revival_time_fast, the second pi/2 advanced by 360 * revival_stark_shift *
        wait. With second_phase 0 an even photon number ends in e; with 180 in g (v1 play_parity_pulse's default)."""
        m = self.mode(mode)
        if fast:
            hp, wait = m.rung("ge", 0), m.revival_time_fast
            off = 360.0 * m.revival_stark_shift * wait
        else:
            hp, wait, off = self.q.ge, m.revival_time, 0.0
        if isinstance(second_phase, Sweep):      # e.g. both parity signs in one program: Sweep(180, 0, 2, "sign")
            phase2 = Sweep(second_phase.start + off, second_phase.stop + off, second_phase.n, second_phase.name)
        else:
            phase2 = (second_phase + off) % 360
        keys = (f"{mode}:revival_time_fast", f"{mode}:revival_stark_shift") if fast else (f"{mode}:revival_time",)
        return Timeline(play(hp.hpi()), delay(wait), play(hp.hpi(phase=phase2)), name=f"parity_{mode}", keys=keys)

    def prep_storage(self, stor, state: str = "1", mode: str = "M1", gap: float = TABLE_GAP) -> Timeline:
        """A storage state from |g, 0, 0>, through M1 (v1 qsim init_fock and prep tables): the qubit pulse, e-f pi,
        the f0-g1 sideband (M1:ladder.f0-g1.pi), then the M1-S<k> swap pi; each pulse with `gap` before and after
        (v1 custom_pulse). state: "0" (nothing), "1" (ge pi), "+x"/"-x"/"+y"/"-y" (ge pi/2 at 0, 180, 90, 270 deg:
        (|0> + e^(i phi)|1>) / sqrt(2) in the storage, up to the phases of the later pulses). The qubit ends in g."""
        phases = {"+x": 0.0, "+": 0.0, "-x": 180.0, "-": 180.0, "+y": 90.0, "-y": 270.0}
        if state == "0":
            return Timeline(name=f"prep_storage_{stor_name(stor)}_0")
        if state == "1":
            first = self.q.ge.pi()
        elif state in phases:
            first = self.q.ge.hpi(phase=phases[state])
        else:
            raise ValueError(f"state must be '0', '1', '+x', '-x', '+y' or '-y', got {state!r}")
        m = self.mode(mode)
        ops = []
        for p in (first, self.q.ef.pi(), m.sideband(0).pi(), self.pair(stor).swap.pi()):
            ops += [delay(gap), play(p), delay(gap)]
        return Timeline(*ops, name=f"prep_storage_{stor_name(stor)}_{state}")

    def get(self, target: str, key: str, default=None):
        return self.values.get(target, {}).get(key, default)

    def targets(self) -> list[str]:
        return sorted(self.values)
