"""The typed device model: every number needed to run an experiment, with a contract.

Compared to the V1 ``cfg.device`` / ``cfg.hw`` AttrDict:

- **One place for each quantity.** The f0-g1 pulse lives only in ``ladder.fg[0]``; the ge pi in
  ``qubit.pulses["pi_ge"]``. The ladder's ``ge[0]`` / ``ef[0]`` are their own calibrated
  photon-resolved pulses (they were calibrated separately in V1 too), not copies.
- **Scalars, not one-element lists** (one qubit; the ``[qTest]`` index is gone).
- **Units in the field names** (``_mhz``, ``_us``). Gains are DAC int codes everywhere in this
  model and in the gate API; the conversion to the V2 fraction happens once, in :mod:`gates`.
- **Fail loud.** ``extra="forbid"``: a misspelled or retired key is an error at load, not a
  silent default deep in a pulse builder. Placeholder values (frequency 0, the CSV ``-1`` rows)
  are dropped at conversion, never carried.
- **A way to grow.** ``scratch`` holds untyped new parameters while a measurement is being
  developed; promote a key to a typed field (bump ``SCHEMA_VERSION`` and add a migration) when it
  is stable. ``provenance`` records the last write of each path.

The V1 files stay the source of truth until migration day: :func:`load_v1` converts them.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

#: Version of the device model schema. Bump it and add an entry to ``MIGRATIONS`` when a field
#: is added, renamed or removed, so that old snapshots still load.
SCHEMA_VERSION = 1

#: ``{from_version: fn(raw_dict) -> raw_dict at from_version + 1}``.
MIGRATIONS: dict[int, Callable[[dict], dict]] = {}

#: V1 tProc clock (MHz): V1 configs give the readout trigger offset in tProc cycles.
V1_TPROC_MHZ = 430.08


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------------------
# Calibration sections
# --------------------------------------------------------------------------------------


class PulseCal(_Model):
    """One calibrated pulse. ``gain`` is a DAC int code; ``freq_mhz`` None = owner's frequency."""

    gain: int = Field(ge=0, le=32767)
    sigma_us: float = Field(gt=0, description="gauss: sigma; flat_top: ramp sigma")
    length_us: float = Field(0.0, ge=0, description="flat_top only: length of the flat part")
    shape: Literal["gauss", "flat_top"] = "gauss"
    freq_mhz: float | None = Field(None, gt=0)


class QubitCal(_Model):
    f_ge_mhz: float = Field(gt=0)
    f_ef_mhz: float = Field(gt=0)
    t1_us: float | None = None
    t1_ef_us: float | None = None
    pulses: dict[str, PulseCal] = Field(
        description="pi_ge, hpi_ge, pi_ef, hpi_ef, plus named variants (slow_pi_ge, ...)"
    )

    @field_validator("pulses")
    @classmethod
    def _core_pulses(cls, v: dict[str, PulseCal]) -> dict[str, PulseCal]:
        missing = {"pi_ge", "hpi_ge", "pi_ef", "hpi_ef"} - set(v)
        if missing:
            raise ValueError(f"qubit.pulses needs {sorted(missing)}")
        return v


class ReadoutCal(_Model):
    freq_mhz: float = Field(gt=0)
    gain: int = Field(ge=0, le=32767)
    length_us: float = Field(gt=0)
    trig_offset_us: float = Field(ge=0, le=10)
    relax_delay_us: float = Field(ge=0)
    phase_deg: float = 0.0
    threshold: float = Field(description="on I after rotation, in per-sample ADC units")
    i_g: float | None = None
    i_e: float | None = None
    confusion: dict[str, list[float]] = Field(
        default_factory=dict, description="2x2 row-major P(measured | prepared), by reset mode"
    )

    # Strumento reads these two names by duck typing (core/program.py).
    @property
    def relax_delay(self) -> float:
        return self.relax_delay_us

    @property
    def trig_offset(self) -> float:
        return self.trig_offset_us


class Transition(_Model):
    """One rung of the photon-number ladder: a pi pulse, and an optional pi/2 pulse."""

    pi: PulseCal
    hpi: PulseCal | None = None

    @field_validator("pi", "hpi")
    @classmethod
    def _needs_freq(cls, v: PulseCal | None) -> PulseCal | None:
        if v is not None and v.freq_mhz is None:
            raise ValueError("a ladder pulse needs its own freq_mhz")
        return v


class LadderCal(_Model):
    """Photon-resolved transitions with the cavity in Fock state n (list index = n).

    ``ge[n]``: |g,n> -> |e,n>, ``ef[n]``: |e,n> -> |f,n> (qubit drive line);
    ``fg[n]``: |f,n> -> |g,n+1> (sideband line; ``fg[0]`` is the f0-g1 pulse).
    """

    ge: list[Transition]
    ef: list[Transition]
    fg: list[Transition]

    def max_photons(self) -> int:
        """Largest n for which ``fock(n)`` can be prepared."""
        return min(len(self.ge), len(self.ef), len(self.fg))


class ModeCal(_Model):
    freq_mhz: float = Field(gt=0)
    chi_ge_mhz: float | None = None
    chi_ef_mhz: float | None = None
    kerr_mhz: float | None = None
    revival_time_us: float | None = None
    displace_sigma_us: float | None = None
    gain_to_alpha: float | None = None


class SwapCal(_Model):
    """A coupler-driven swap (M1-Sn, M1-Dn, ...): flat-top on the coupler flux line."""

    freq_mhz: float = Field(gt=0)
    gain: int = Field(ge=0, le=32767)
    pi_us: float = Field(gt=0)
    hpi_us: float | None = Field(None, gt=0)
    ramp_sigma_us: float = Field(0.005, gt=0)


class FloquetSwapCal(_Model):
    """A Floquet (fractional) swap of the M1-Sn table: one 1/pi_frac of a full swap."""

    freq_mhz: float = Field(gt=0)
    gain: int = Field(ge=0, le=32767)
    length_us: float = Field(gt=0)
    ramp_sigma_us: float = Field(gt=0)
    pi_frac: int = Field(gt=0)
    waveform: str = "flat_top"
    gauss_sigma_us: float | None = None
    gauss_n_sigma: float | None = None
    phase_from_deg: dict[str, float] = Field(
        default_factory=dict, description="phase picked up by this mode per swap of each other mode"
    )


class IdleCal(_Model):
    """Storage idle phases and frequency shifts (S1..S7), per V1 ``device.storage``."""

    phase_deg: list[list[float]] = Field(default_factory=list)
    freq_mhz: list[float] = Field(default_factory=list)


class ResetCal(_Model):
    """Settings of the reset gates (:class:`multimode.gates.ResetOps`)."""

    dump: str = Field("M1-D2", description="swap that empties M1 into the lossy dump mode")
    dump_photons: int = Field(2, ge=0, description="chi-dressed dump pulses for n = 0..N")
    settle_us: float = Field(0.1, ge=0, description="readout-to-branch latency margin")
    wait_us: float = Field(2.0, ge=0, description="wait after each conditional pi")


class Calibration(_Model):
    qubit: QubitCal
    readout: ReadoutCal
    ladder: LadderCal
    modes: dict[str, ModeCal]
    swaps: dict[str, SwapCal]
    floquet: dict[str, FloquetSwapCal] = Field(default_factory=dict)
    idle: IdleCal = Field(default_factory=IdleCal)
    reset: ResetCal = Field(default_factory=ResetCal)


class Line(_Model):
    dac: int = Field(ge=0)
    nyquist: Literal[1, 2] = 1


class Lines(_Model):
    """The copper: which DAC plays which line. Shared by every lineage of the calibration."""

    qubit: Line
    sideband: Line
    manipulate: Line
    storage: Line
    coupler: Line
    readout: Line
    readout_adc: int = Field(ge=0)


# --------------------------------------------------------------------------------------
# The device model
# --------------------------------------------------------------------------------------


class DeviceModel(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    lines: Lines
    calib: Calibration
    scratch: dict[str, Any] = Field(
        default_factory=dict, description="untyped new parameters, promoted to fields when stable"
    )
    provenance: dict[str, str] = Field(
        default_factory=dict, description="dotted path -> 'ISO time | source' of the last write"
    )
    source: dict[str, Any] = Field(
        default_factory=dict, description="where this model came from (V1 version IDs, notes)"
    )

    # -- access by dotted path ------------------------------------------------------------

    def get(self, path: str) -> Any:
        """``model.get("calib.ladder.fg.0.pi.length_us")``; ``scratch.<key>`` works too."""
        obj: Any = self
        for part in path.split("."):
            if isinstance(obj, list):
                obj = obj[int(part)]
            elif isinstance(obj, dict):
                obj = obj[part]
            else:
                if part not in type(obj).model_fields:
                    raise KeyError(f"{path!r}: {type(obj).__name__} has no field {part!r}")
                obj = getattr(obj, part)
        return obj

    def apply(self, updates: Iterable[CalUpdate], *, source: str = "") -> DeviceModel:
        """A new, validated model with ``updates`` applied; this model is not changed."""
        raw = self.model_dump()
        now = _dt.datetime.now().isoformat(timespec="seconds")
        for u in updates:
            *head, last = u.path.split(".")
            parent = self.get(".".join(head)) if head else self
            if isinstance(parent, BaseModel) and last not in type(parent).model_fields:
                raise KeyError(f"{u.path!r}: {type(parent).__name__} has no field {last!r}")
            node: Any = raw
            for part in head:
                node = node[int(part)] if isinstance(node, list) else node[part]
            if isinstance(node, list):
                node[int(last)] = u.value
            else:
                node[last] = u.value  # a model field, or a key of a dict field (new keys allowed)
            raw["provenance"][u.path] = f"{now} | {u.source or source}"
        return DeviceModel.model_validate(raw)

    # -- files ------------------------------------------------------------------------------

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)

    @classmethod
    def from_dict(cls, raw: dict) -> DeviceModel:
        """Validate a raw dict, after migrating it from an older schema version."""
        raw = dict(raw)
        version = int(raw.get("schema_version", 1))
        while version < SCHEMA_VERSION:
            raw = MIGRATIONS[version](raw)
            version += 1
            raw["schema_version"] = version
        return cls.model_validate(raw)

    @classmethod
    def from_yaml(cls, text: str) -> DeviceModel:
        return cls.from_dict(yaml.safe_load(text))


@dataclass(frozen=True)
class CalUpdate:
    """One proposed calibration change, as an experiment's ``analyze`` reports it.

    Nothing changes until someone applies it (``model.apply(updates)``): an experiment proposes,
    a person or autocal accepts. ``old`` is filled in for display.
    """

    path: str
    value: Any
    old: Any = None
    source: str = ""

    def __str__(self) -> str:
        return f"{self.path}: {self.old!r} -> {self.value!r}  ({self.source})"


# --------------------------------------------------------------------------------------
# Conversion from the V1 files
# --------------------------------------------------------------------------------------


def _one(v: Any) -> Any:
    """V1 stores one-qubit scalars as one-element lists."""
    return v[0] if isinstance(v, list) and len(v) == 1 else v


def _v1_pulse(p: dict, freq: float | None = None) -> PulseCal:
    shape = _one(p["type"])
    return PulseCal(
        gain=int(_one(p["gain"])),
        sigma_us=float(_one(p["sigma"])),
        length_us=float(_one(p.get("length", 0.0)) or 0.0) if shape == "flat_top" else 0.0,
        shape=shape,
        freq_mhz=freq if freq is not None else (float(_one(p["frequency"])) if "frequency" in p else None),
    )


def _v1_ladder(mp: dict, dropped: list[str]) -> LadderCal:
    """V1 ``device.multiphoton`` (parallel lists, photon number = index) -> typed rungs."""

    def rungs(key: str) -> list[Transition]:
        pi, hpi = mp["pi"][key], mp.get("hpi", {}).get(key)
        out = []
        for n in range(len(pi["frequency"])):
            def entry(table: dict, n: int = n) -> PulseCal | None:
                freq = float(table["frequency"][n])
                if freq <= 0:  # V1 placeholder rows (frequency 0): drop, never carry
                    return None
                return PulseCal(
                    gain=int(table["gain"][n]),
                    sigma_us=float(table["sigma"][n]),
                    length_us=float(table["length"][n]) if table["type"][n] == "flat_top" else 0.0,
                    shape=table["type"][n],
                    freq_mhz=freq,
                )

            p = entry(pi)
            if p is None:
                break
            h = entry(hpi) if hpi is not None and n < len(hpi["frequency"]) else None
            if hpi is not None and h is None and n < len(hpi["frequency"]):
                dropped.append(f"device.multiphoton.hpi.{key}[{n}] (placeholder, frequency 0)")
            out.append(Transition(pi=p, hpi=h))
        return out

    return LadderCal(ge=rungs("gn-en"), ef=rungs("en-fn"), fg=rungs("fn-gn+1"))


def _read_csv(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


def _num(s: str | None) -> float | None:
    try:
        v = float(s) if s not in (None, "") else None
    except ValueError:
        return None
    return v if v is not None and math.isfinite(v) else None


def _v1_swaps(rows: list[dict], dropped: list[str]) -> dict[str, SwapCal]:
    out = {}
    for r in rows:
        name, freq = r["stor_name"], _num(r.get("freq (MHz)"))
        if name == "M1":  # the retired f0-g1 store (single source is the ladder since 2026-06-23)
            dropped.append("man1_storage_swap row 'M1' (retired f0-g1 store; use ladder.fg[0])")
            continue
        if freq is None or freq <= 0:
            continue  # V1 placeholder rows (-1)
        hpi = _num(r.get("h_pi (mus)"))
        out[name] = SwapCal(
            freq_mhz=freq,
            gain=int(float(r["gain (DAC units)"])),
            pi_us=float(r["pi (mus)"]),
            hpi_us=hpi if hpi and hpi > 0 else None,
        )
    return out


def _v1_floquet(rows: list[dict]) -> dict[str, FloquetSwapCal]:
    out = {}
    for r in rows:
        phases = {
            k[len("phase_from_"):-len(" (deg)")]: float(v)
            for k, v in r.items() if k.startswith("phase_from_") and v not in (None, "")
        }
        out[r["stor_name"]] = FloquetSwapCal(
            freq_mhz=float(r["freq (MHz)"]),
            gain=int(float(r["gain (DAC units)"])),
            length_us=float(r["len (mus)"]),
            ramp_sigma_us=float(r["ramp_sigma (mus)"]),
            pi_frac=int(float(r["pi_frac"])),
            waveform=r.get("waveform") or "flat_top",
            gauss_sigma_us=_num(r.get("gauss_sigma (mus)")),
            gauss_n_sigma=_num(r.get("gauss_n_sigma")),
            phase_from_deg=phases,
        )
    return out


def _v1_line(dacs: dict, key: str) -> Line:
    d = dacs[key]
    return Line(dac=int(_one(d["ch"])), nyquist=int(_one(d["nyquist"])))


def load_v1(hw: dict, m1_csv: str, fl_csv: str, *, source: dict | None = None) -> DeviceModel:
    """Convert the V1 hardware YAML (parsed) + the two swap CSVs (text) to a :class:`DeviceModel`.

    The gains are carried over as they are (V1 DAC codes). They do not transfer 1:1 to V2 for
    gaussian pulses (docs/v2/migration-plan.md); recalibrate on V2 before trusting them.
    """
    dev, soc = hw["device"], hw["hw"]["soc"]
    dropped: list[str] = []

    q = dev["qubit"]
    qubit = QubitCal(
        f_ge_mhz=float(_one(q["f_ge"])),
        f_ef_mhz=float(_one(q["f_ef"])),
        t1_us=float(_one(q["T1"])) if "T1" in q else None,
        t1_ef_us=float(_one(q["T1_ef"])) if "T1_ef" in q else None,
        pulses={name: _v1_pulse(p) for name, p in q["pulses"].items()},
    )

    ro = dev["readout"]
    confusion = {
        key[len("confusion_matrix_"):]: [float(x) for x in ro[key]]
        for key in ro if key.startswith("confusion_matrix_")
    }
    readout = ReadoutCal(
        freq_mhz=float(_one(ro["frequency"])),
        gain=int(_one(ro["gain"])),
        length_us=float(_one(ro["readout_length"])),
        trig_offset_us=float(_one(ro["trig_offset"])) / V1_TPROC_MHZ,
        relax_delay_us=float(_one(ro["relax_delay"])),
        phase_deg=float(_one(ro["phase"])) % 360.0,
        threshold=float(_one(ro["threshold"])),
        i_g=float(_one(ro["Ig"])) if "Ig" in ro else None,
        i_e=float(_one(ro["Ie"])) if "Ie" in ro else None,
        confusion=confusion,
    )
    dropped += [f"device.readout.{k}" for k in ("threshold_list", "man1_drive_list", "man2_drive_list") if k in ro]

    man = dev["manipulate"]
    modes = {}
    for i, f in enumerate(man["f_ge"]):
        def at(key: str, i: int = i) -> float | None:
            v = man.get(key)
            if v is None:
                return None
            v = v if isinstance(v, list) else [v]
            return float(v[i]) if i < len(v) else None

        modes[f"man{i + 1}"] = ModeCal(
            freq_mhz=float(f),
            chi_ge_mhz=at("chi_ge"),
            chi_ef_mhz=at("chi_ef"),
            kerr_mhz=at("kerr"),
            revival_time_us=at("revival_time"),
            displace_sigma_us=at("displace_sigma"),
            gain_to_alpha=at("gain_to_alpha"),
        )

    stor = dev.get("storage", {})
    idle = IdleCal(
        phase_deg=[[float(x) for x in row] for row in stor.get("idling_phase", [])],
        freq_mhz=[float(x) for x in stor.get("idling_freq", [])],
    )

    dump_idx = 2
    reset = ResetCal(dump=f"M1-D{dump_idx}")
    dropped += [f"device.active_reset.{k}" for k in dev.get("active_reset", {})]
    dropped += [f"device.{k}" for k in ("optimal_control", "multiphoton_config") if k in dev]

    flux_low, flux_high = _v1_line(soc["dacs"], "flux_low"), _v1_line(soc["dacs"], "flux_high")
    if flux_low != flux_high:
        raise NotImplementedError("flux_low and flux_high on different DACs: add a band split")
    lines = Lines(
        qubit=_v1_line(soc["dacs"], "qubit"),
        sideband=_v1_line(soc["dacs"], "sideband"),
        manipulate=_v1_line(soc["dacs"], "manipulate_in"),
        storage=_v1_line(soc["dacs"], "storage_in"),
        coupler=flux_low,
        readout=_v1_line(soc["dacs"], "readout"),
        readout_adc=int(_one(soc["adcs"]["readout"]["ch"])),
    )

    calib = Calibration(
        qubit=qubit,
        readout=readout,
        ladder=_v1_ladder(dev["multiphoton"], dropped),
        modes=modes,
        swaps=_v1_swaps(_read_csv(m1_csv), dropped),
        floquet=_v1_floquet(_read_csv(fl_csv)),
        idle=idle,
        reset=reset,
    )
    src = dict(source or {})
    src["converted_from"] = "v1"
    src["gains"] = "V1 DAC codes, not rescaled for V2"
    src["not_converted"] = dropped
    return DeviceModel(lines=lines, calib=calib, source=src)


def load_v1_version(
    hw_id: str, m1_id: str, fl_id: str, *, root: str | Path = r"C:\python\multimode_expts\configs\versions"
) -> DeviceModel:
    """Load V1 config versions (``CFG-HW-...``, ``CFG-M1-...``, ``CFG-FL-...``) read-only."""
    root = Path(root)
    hw = yaml.safe_load((root / "hardware_config" / f"{hw_id}.yml").read_text(encoding="utf-8"))
    m1 = (root / "man1_storage_swap" / f"{m1_id}.csv").read_text(encoding="utf-8")
    fl = (root / "floquet_storage_swap" / f"{fl_id}.csv").read_text(encoding="utf-8")
    return load_v1(hw, m1, fl, source={"v1_versions": {"HW": hw_id, "M1": m1_id, "FL": fl_id}})


def model_json(model: DeviceModel) -> str:
    """Canonical JSON (for HDF5 attributes and hashing)."""
    return json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
