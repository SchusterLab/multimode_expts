"""The typed device model: native labdev values (mmlab/core/keys.py) and the v2 wiring, as frozen objects with pulse
factories. Phase 1 types the qubit target `q`; the other targets are kept as validated values (`dev.get`).

    dev = Device.from_ctx(ctx)                    # in a labdev job (or Device.from_values(values, wiring))
    dev.q.ge.pi()                                 # Pulse(line="qubit", freq=f_ge, gain=pi_gain, gauss 4 sigma, ...)
    dev.q.ge.hpi(phase=90)                        # the calibrated pi/2 pulse at 90 degrees
    dev.q.ef.pi(gain=Sweep(0, 0.5, 51))           # any field may be overridden, any numeric one by a Sweep
    dev.q.readout.pulse(), dev.q.readout.threshold
    dev.q.active_reset.pi_ge, .settle

Every factory records the keys it read in `Pulse.reads` ("q:qubit.f_ge", ...); an overridden field is not read, so it
is not recorded. `line` is a wiring role (mm_hw: qubit, readout, sideband, manipulate_in, storage_in, flux_low,
flux_high); the generator behind it is `dev.wiring`'s business (the compiler's), never a pulse's.

Units as everywhere in mmlab/core: MHz, us, degrees, gain as a fraction of full scale.

Pure: no labdev, no qick, no v1 code.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from . import keys as K
from .pulse import CONST, Envelope, Pulse, Sweep, Value

GAUSS_SIGMAS = 4.0            # a gauss pulse is 4 sigma long (the port's `_named_arb(..., 4, ...)`)
SETUP_ROOTS = tuple(sorted({k.pattern.split(".")[0] for k in K.SETUP} | set(K.LEGACY_ROOTS)))


class Missing(KeyError):
    """A factory needs a key the configuration does not hold."""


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


@dataclass(frozen=True)
class Readout:
    """The qubit's readout, typed. `reads` lists the keys its fields came from."""
    freq: float
    gain: float
    length: float
    trig_offset: float
    phase: float = 0.0
    threshold: float | None = None
    relax_delay: float | None = None
    Ig: float | None = None
    Ie: float | None = None
    line: str = "readout"
    reads: tuple[str, ...] = field(default=(), compare=False)

    def pulse(self, **over) -> Pulse:
        """The readout tone as a Pulse (const, `length` long); overrides for freq, gain, length, phase."""
        fields = dict(freq=self.freq, gain=self.gain, length=self.length, phase=self.phase)
        bad = set(over) - set(fields) - {"name"}
        if bad:
            raise TypeError(f"readout.pulse(): unknown override(s) {sorted(bad)}")
        name = over.pop("name", "q.readout")
        used = {f"readout.{f}" for f in fields if f not in over}
        reads = tuple(k for k in self.reads if k.split(":", 1)[1] in used)
        return Pulse(line=self.line, envelope=CONST, name=name, reads=reads, **{**fields, **over})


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
        return Transition(self.target, "ge", "qubit", "qubit.f_ge", MappingProxyType({"pi": "pi", "hpi": "hpi"}),
                          self.values)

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

    def get(self, target: str, key: str, default=None):
        return self.values.get(target, {}).get(key, default)

    def targets(self) -> list[str]:
        return sorted(self.values)
