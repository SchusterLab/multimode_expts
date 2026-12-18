"""The native labdev key schema of BF5: which keys each target may hold, with unit, type and validator.

A labdev configuration version is `{target: {key: value}}` (labdev/config.py). This module says what our targets and
keys are (docs/labdev/rebuild.md decision 2, docs/labdev/keys.md):

  target   kind    what
  q        qubit   the transmon with its readout: qubit.*, readout.*, active_reset.*
  M1, M2   mode    manipulate modes: freq, chi, Kerr, displacement scale, the M1 photon ladder (ladder.*), and the row of
                   the swap dataset with the same name (swap.*: the f0-g1 sideband as v1 stores it)
  S1..S7   storage storage modes: freq, idling_freq, idling_phase.S<k>
  M1+M2    joint   the v1 multiphoton_joint tables (qubit and M2 pulses that depend on the photons in M1 and M2)
  M1-S1..  row     a row of the v1 swap datasets: swap.*, joint_parity.*, floquet.*. Any other row name of the
                   v1 datasets (M2-S1, M1-D2, M1-C, M1_ce, S1-S3, ...) is a row target too
  ""       setup   values of the whole setup: coupler.current, the flux-line ramp sigmas, optimal-control pulses

Rules: one key per physical value; scalars, not one-element lists; MHz, us, degrees; gains as the fraction of full
scale that tProc v2 takes (-1..1; the v1 DAC number divided by 32766, exact at the register, see mmlab/hw.py).
qmeas spelling where the meaning is the same (`qubit.f_ge`, `qubit.pi_gain`, `qubit.pi_sigma`, `readout.freq`,
`readout.gain`, `readout.length`, `readout.trig_offset`, `readout.threshold`), our own names for the rest.
Experiment defaults (reps, spans) are not keys.

Keys flagged `v1=True` are carried over in their v1 shape or v1 units (a list, a value read
by nothing). They pass through losslessly so the ports keep working; each becomes native (or is deleted) when the
phase that owns it is rebuilt (rebuild.md decision 7). `docs/labdev/keys.md` lists them.

A key pattern may hold placeholders in angle brackets (`ladder.<transition>.pi.freq`): one dotted segment each.

Pure: no labdev, no qick, no v1 code.
"""
from __future__ import annotations

import math
import re
from functools import cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

Unit = Literal["MHz", "us", "deg", "fs", "A", "ADU", "1", "alpha/fs", "v1", ""]
Type = Literal["number", "str", "list"]

MAXV = 32766      # v1 DAC full scale: v2 gain = DAC units / MAXV (mmlab/hw.py)
LINES = ("qubit", "readout", "sideband", "manipulate_in", "storage_in", "flux_low", "flux_high")  # mm_hw roles
SHAPES = ("gauss", "flat_top", "const")
FLOQUET_WAVEFORMS = ("flat_top", "preload_flattop", "gauss", "gaussian", "arb")   # v1 FloquetStorageSwapDataset
SCHEMA_NAME = "mmlab-native-1"     # value of "":mmlab.schema in a native configuration
LEGACY_ROOTS = ("mm", "hw")        # "" keys of the v1 form (mm.*) and a stray hw.* key: never native, ignored


class Key(BaseModel):
    """One key of a target kind: pattern (dotted, placeholders in <>), unit, type and limits."""
    model_config = ConfigDict(frozen=True)

    pattern: str
    unit: Unit
    type: Type = "number"
    doc: str = ""
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] | None = None
    default: Any = None
    v1: bool = False         # v1 shape or units, carried over unchanged (not native yet)
    qmeas: bool = False      # spelled as qubit-measurement's qmeas spells it

    @property
    def regex(self) -> re.Pattern:
        return _regex(self.pattern)

    def check(self, value):
        """-> value (unchanged) if it is valid for this key, else ValueError. None means 'not set' and is valid."""
        if value is None:
            return None
        if self.type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{self.pattern}: a number, got {type(value).__name__} {value!r}")
            if math.isnan(value) or math.isinf(value):
                raise ValueError(f"{self.pattern}: {value!r} is not a finite number")
            if self.lo is not None and value < self.lo or self.hi is not None and value > self.hi:
                raise ValueError(f"{self.pattern}: {value!r} {self.unit} is outside [{self.lo}, {self.hi}]")
        elif self.type == "str":
            if not isinstance(value, str):
                raise ValueError(f"{self.pattern}: a string, got {type(value).__name__} {value!r}")
            if self.choices and value not in self.choices:
                raise ValueError(f"{self.pattern}: {value!r} is not one of {self.choices}")
        elif self.type == "list":
            if not isinstance(value, list):
                raise ValueError(f"{self.pattern}: a list, got {type(value).__name__} {value!r}")
        return value


# named placeholders with their own syntax (any other <name> is one dotted segment)
PLACEHOLDERS = {"transition": r"(?:g\d+-e\d+|e\d+-f\d+|f\d+-g\d+)"}     # the M1 photon ladder


@cache
def _regex(pattern: str) -> re.Pattern:
    def part(p: str) -> str:
        if not (p.startswith("<") and p.endswith(">")):
            return re.escape(p)
        alts = p[1:-1].split("|")
        if len(alts) == 1 and alts[0] in PLACEHOLDERS:
            return PLACEHOLDERS[alts[0]]
        return "(?:" + "|".join(map(re.escape, alts)) + ")" if len(alts) > 1 else r"[^.]+"
    return re.compile(r"\.".join(part(p) for p in pattern.split(".")) + r"\Z")


def K(pattern, unit, doc="", **kw) -> Key:
    return Key(pattern=pattern, unit=unit, doc=doc, **kw)


def _gain(pattern, doc, **kw):
    return K(pattern, "fs", doc, lo=-1.0, hi=1.0, **kw)


def _shape(pattern, doc):
    return K(pattern, "", doc, type="str", choices=SHAPES)


def _qubit_pulse(name: str, what: str, qmeas: bool = False, freq: bool = False) -> list[Key]:
    keys = [_gain(f"qubit.{name}_gain", f"{what}: gain", qmeas=qmeas),
            K(f"qubit.{name}_sigma", "us", f"{what}: Gaussian sigma (gauss: the pulse is 4 sigma long; flat_top: the "
              f"ramp sigma)", lo=0.0, qmeas=qmeas),
            K(f"qubit.{name}_flat", "us", f"{what}: flat part of a flat_top pulse (v1 `length`; 0 for gauss)", lo=0.0),
            _shape(f"qubit.{name}_shape", f"{what}: envelope")]
    if freq:
        keys.append(K(f"qubit.{name}_freq", "MHz", f"{what}: frequency (its own, not f_ge)"))
    return keys


QUBIT = [
    K("qubit.f_ge", "MHz", "g-e transition frequency", qmeas=True),
    K("qubit.f_ef", "MHz", "e-f transition frequency", qmeas=True),
    K("qubit.T1", "us", "g-e energy relaxation time", lo=0.0, qmeas=True),
    K("qubit.T1_ef", "us", "e-f energy relaxation time", lo=0.0),
    K("qubit.T2r", "us", "g-e Ramsey dephasing time T2*", lo=0.0, qmeas=True),
    K("qubit.T2e", "us", "g-e Hahn echo time T2E", lo=0.0, qmeas=True),
    K("qubit.ramp_sigma", "us", "v1 device.qubit.ramp_sigma (read only by deprecated v1 experiments)", lo=0.0),
    K("qubit.ramp_sigma_num", "1", "v1 device.qubit.ramp_sigma_num (ramp length in sigmas; deprecated v1 experiments)"),
    *_qubit_pulse("pi", "g-e pi pulse", qmeas=True),
    *_qubit_pulse("hpi", "g-e pi/2 pulse"),
    *_qubit_pulse("pi_ef", "e-f pi pulse"),
    *_qubit_pulse("hpi_ef", "e-f pi/2 pulse"),
    *_qubit_pulse("pi_broadband", "short (broadband) g-e pi pulse", freq=True),
    *_qubit_pulse("slow_pi", "slow g-e pi pulse"),
    *_qubit_pulse("very_slow_pi", "very slow g-e pi pulse"),
    *_qubit_pulse("very_slow_hpi", "very slow g-e pi/2 pulse"),
    K("readout.freq", "MHz", "readout tone at the board (the generator frequency; on BF5 the LO makes RF = 8800 - "
      "freq)", qmeas=True),
    _gain("readout.gain", "readout tone gain", qmeas=True),
    K("readout.phase", "deg", "phase of the readout tone (v1 readout.phase; rotates the IQ plane in hardware)"),
    K("readout.length", "us", "readout window and tone length", lo=0.0, qmeas=True),
    K("readout.trig_offset", "us", "ADC trigger offset after the tone starts (v1: tProc v1 cycles / 430.08)",
      lo=0.0, qmeas=True),
    K("readout.threshold", "ADU", "single-shot threshold on I (per sample, after the readout phase)", qmeas=True),
    K("readout.threshold_list", "v1", "v1 readout.threshold_list (per readout, per lane)", type="list", v1=True),
    K("readout.Ig", "ADU", "mean I of g (single shot)"),
    K("readout.Ie", "ADU", "mean I of e (single shot)"),
    K("readout.relax_delay", "us", "wait between shots", lo=0.0),
    K("readout.confusion.plain", "1", "confusion matrix [P(g|g), P(e|g), P(g|e), P(e|e)], no reset", type="list"),
    K("readout.confusion.reset", "1", "confusion matrix with reset", type="list"),
    K("readout.confusion.active_reset", "1", "confusion matrix with active reset", type="list"),
    K("readout.confusion.sequential", "1", "confusion matrices of the sequential multiparity readout, "
      "C[prepared n][measured n][read step] (n mod 4; acceptance node readout_calibration, mmlab/calib/acceptance.py)",
      type="list"),
    K("readout.confusion.sequential_modes", "1", "the read modes of readout.confusion.sequential in step order (0: M1, "
      "k: S<k>)", type="list"),
    K("readout.man1_drive_list", "v1", "v1 readout.man1_drive_list", type="list", v1=True),
    K("readout.man2_drive_list", "v1", "v1 readout.man2_drive_list", type="list", v1=True),
    K("active_reset.settle", "us", "wait from the end of a readout to the feedback decision (MMProgramV2 "
      "FEEDBACK_SETTLE_US)", lo=0.0, default=0.20),
    K("active_reset.margin", "us", "extra wait after the settle time (FEEDBACK_MARGIN_US)", lo=0.0, default=0.0),
    K("active_reset.wait", "us", "wait after each conditional pulse (FEEDBACK_WAIT_FIN_US)", lo=0.0, default=2.0),
    K("active_reset.qubit_ge", "v1", "v1 device.active_reset.qubit_ge (read by nothing)", type="list", v1=True),
    K("active_reset.qubit_ef", "v1", "v1 device.active_reset.qubit_ef (read by nothing)", type="list", v1=True),
    K("active_reset.M_lossy", "v1", "v1 device.active_reset.M_lossy (read by nothing)", type="list", v1=True),
    K("active_reset.relax_delay", "us", "v1 device.active_reset.relax_delay (read by nothing)", lo=0.0, v1=True),
]

LADDER_FIELDS = [
    K("ladder.<transition>.<pi|hpi>.freq", "MHz", "M1 photon ladder: drive frequency of the pulse (transition g<n>-e<n>, "
      "e<n>-f<n> on the qubit line, f<n>-g<n+1> on the sideband line; v1 device.multiphoton); 0: not calibrated",
      lo=0.0),
    _gain("ladder.<transition>.<pi|hpi>.gain", "M1 photon ladder: gain"),
    K("ladder.<transition>.<pi|hpi>.length", "us", "M1 photon ladder: flat part of a flat_top (0 for gauss: the pulse "
      "is 4 sigma long)", lo=0.0),
    K("ladder.<transition>.<pi|hpi>.sigma", "us", "M1 photon ladder: Gaussian sigma (flat_top: the ramp sigma)", lo=0.0),
    _shape("ladder.<transition>.<pi|hpi>.shape", "M1 photon ladder: envelope"),
]

POLY_NOTE = ("polynomial in the gain fraction (np.polyval order: highest power first); the v1 column held it in DAC "
             "units, coefficient of power p x 32766**p here")
SWAP_ROW = [
    K("swap.freq", "MHz", "swap (sideband) frequency; v1 swap dataset `freq (MHz)`"),
    K("swap.precision", "MHz", "v1 swap dataset `precision (MHz)`"),
    K("swap.pi", "us", "full-swap length (the flat part of the flat_top; v1 rows use -1 for not set); v1 `pi (mus)`"),
    K("swap.hpi", "us", "half-swap length (flat part); v1 `h_pi (mus)`"),
    _gain("swap.gain", "swap gain; v1 `gain (DAC units)`"),
    K("swap.ramp_sigma", "us", "ramp sigma of the swap's flat_top; not set: \"\":storage.ramp_sigma (what v1 used for "
      "every row; no v1 column)", lo=0.0),
    K("swap.line_freq", "MHz", "the weak-drive line of this swap (storage spectroscopy node, mmlab/calib/storage.py): "
      "with swap.line_gain one point of the shift model f(g) = f0 + a g^2 that seeds the swap at another gain and the "
      "Floquet frequency (no v1 column)"),
    _gain("swap.line_gain", "the drive gain of swap.line_freq (no v1 column)"),
    K("swap.rate_poly_g", "MHz", f"beam-splitter rate vs gain, qubit in g: {POLY_NOTE} (v1 `bs_rate_coeffs_g`)",
      type="list"),
    K("swap.rate_poly_e", "MHz", "the same, qubit in e (v1 `bs_rate_coeffs_e`)", type="list"),
    K("swap.freq_poly_g", "MHz", f"swap frequency vs gain, qubit in g: {POLY_NOTE} (v1 `freq_coeffs_g`)", type="list"),
    K("swap.freq_poly_e", "MHz", "the same, qubit in e (v1 `freq_coeffs_e`)", type="list"),
    K("swap.poly_range_g", "fs", "[min, max] gain (fraction) over which the polynomials were fitted, qubit in g (v1 "
      "`gain_range_g`, DAC units / 32766)", type="list"),
    K("swap.poly_range_e", "fs", "the same, qubit in e (v1 `gain_range_e`)", type="list"),
    K("swap.dr_ac_stark_rate", "MHz", "dual-rail pair idle rotation rate"),
    K("swap.dr_jp_phase.<pair>", "deg", "dual-rail phase this pair takes when a joint parity is measured on <pair>"),
    K("joint_parity.freq", "MHz", "joint parity pulse: beam-splitter frequency"),
    _gain("joint_parity.gain", "joint parity pulse: gain"),
    K("joint_parity.length", "us", "joint parity pulse: length (2 x the swap pi)", lo=0.0),
    K("joint_parity.wait", "us", "joint parity pulse: wait after the pulse", lo=0.0),
    K("floquet.pi_frac", "1", "Floquet: number of Floquet pulses per full swap (the calibrated pulse is a pi/pi_frac "
      "swap)", lo=1.0),
    K("floquet.freq", "MHz", "Floquet pulse frequency"),
    _gain("floquet.gain", "Floquet pulse gain"),
    K("floquet.length", "us", "Floquet pulse length (flat part); v1 `len (mus)`", lo=0.0),
    K("floquet.ramp_sigma", "us", "Floquet pulse ramp sigma (preload_flattop rows; v1 flat_top rows used "
      "\"\":manipulate.ramp_sigma)", lo=0.0),
    K("floquet.phase_from.<row>", "deg", "phase this mode takes from a Floquet pulse on <row> (the phase matrix; the "
      "device model applies it as frame coupling)"),
    K("floquet.gauss_n_sigma", "1", "Floquet gauss waveform: length in sigmas"),
    K("floquet.waveform", "", "Floquet waveform kind (v1 `waveform`)", type="str", choices=FLOQUET_WAVEFORMS),
    K("floquet.gauss_sigma", "us", "Floquet gauss waveform: sigma (-1: not used)"),
]

MODE = [
    K("freq", "MHz", "mode frequency, empty mode, qubit in g (v1 device.manipulate.f_ge); the displacement drive"),
    K("chi_ge", "MHz", "shift of the qubit g-e frequency per photon in this mode (g<n>-e<n> = g0-e0 + n chi_ge)"),
    K("chi_ef", "MHz", "shift of the qubit e-f frequency per photon in this mode"),
    K("kerr", "MHz", "self-Kerr: shift of the mode's n -> n+1 frequency per photon (f_n = freq + n kerr)"),
    K("alpha_scale", "1", "parity contrast: vacuum parity at zero displacement (fit of the gain-to-alpha scan; Wigner "
      "parity is divided by it)"),
    K("displace_sigma", "us", "displacement pulse: Gaussian sigma (4 sigma long)", lo=0.0),
    K("freq_to_alpha", "v1", "v1 device.manipulate.freq_to_alpha (read only by the out_and_back port)", v1=True),
    K("gain_to_alpha", "alpha/fs", "displacement |alpha| per unit gain of the displace_sigma Gaussian at freq (v1 per "
      "DAC unit x 32766)", lo=0.0),
    K("revival_stark_shift", "MHz", "qubit Stark shift during the fast parity wait (phase of its second pi/2)"),
    K("revival_time", "us", "parity wait: from the end of the first qubit pi/2 to the start of the second (q:qubit.hpi_*, "
      "played at q:qubit.f_ge); v1 ParityDelay/ParityFreq values are 30 ns shorter; it holds only with f_ge on the "
      "qubit (a pulse detuned by d moves the one-photon fringe from |chi| to |chi| + d)", lo=0.0),
    K("revival_time_fast", "us", "fast parity wait (pi/2 pulses: M1 ladder g0-e0 hpi)", lo=0.0),
    *LADDER_FIELDS,
    *SWAP_ROW,
]

STORAGE = [
    K("freq", "MHz", "storage mode frequency (no v1 value; the swap M1-S<k> is at |freq - M1:freq|)"),
    K("idling_freq", "MHz", "frame rate of this storage while it idles (v1 device.storage.idling_freq): its phase "
      "advances by 360 x idling_freq x t"),
    K("idling_phase.<mode>", "deg", "phase this storage takes from one swap on M1-<mode> (v1 "
      "device.storage.idling_phase[this][<mode>]; the diagonal: from its own swap)"),
]

JOINT = [
    K("joint.<what>.pi.freq.<n1,n2>", "MHz", "v1 device.multiphoton_joint.<what>.pi.frequency['n1,n2']"),
    _gain("joint.<what>.pi.gain.<n1,n2>", "v1 multiphoton_joint gain"),
    K("joint.<what>.pi.length.<n1,n2>", "us", "v1 multiphoton_joint length", lo=0.0),
    K("joint.<what>.pi.sigma.<n1,n2>", "us", "v1 multiphoton_joint sigma", lo=0.0),
    _shape("joint.<what>.pi.shape.<n1,n2>", "v1 multiphoton_joint envelope"),
]

SETUP = [
    K("mmlab.schema", "", f"'{SCHEMA_NAME}' in a configuration that holds native keys", type="str",
      choices=(SCHEMA_NAME,)),
    K("coupler.current", "A", "coupler flux bias (Yokogawa current); the operating point of the branch",
      lo=-5e-3, hi=5e-3),
    K("manipulate.ramp_sigma", "us", "ramp sigma of flat_top pulses on the flux lines (v1 device.manipulate.ramp_sigma)",
      lo=0.0),
    K("storage.ramp_sigma", "us", "ramp sigma of the joint-parity flux pulse (v1 device.storage.ramp_sigma)", lo=0.0),
    K("optimal_control.<family>.<name>.file", "", "optimal-control waveform file (.npz)", type="str"),
    K("optimal_control.<family>.<name>.freq", "v1", "[qubit, manipulate] frequencies, MHz", type="list", v1=True),
    K("optimal_control.<family>.<name>.gain", "v1", "[qubit, manipulate] gains, fraction of full scale", type="list",
      v1=True),
    K("optimal_control.<family>.<name>.phase", "v1", "[qubit, manipulate] phases, deg", type="list", v1=True),
    K("v1.aliases.soc", "", "v1 aliases.soc: the name the v1 code gives the QICK box", type="str", v1=True),
    K("v1.data_management.<what>", "", "v1 data_management.*", type="str", v1=True),
    K("v1.multiphoton_config.file", "", "v1 device.multiphoton_config.file", type="str", v1=True),
]

SCHEMA: dict[str, list[Key]] = {"qubit": QUBIT, "mode": MODE, "storage": STORAGE, "joint": JOINT, "row": SWAP_ROW,
                                "setup": SETUP}
JOINT_TARGET = "M1+M2"
_TARGET_RE = re.compile(r"[A-Za-z0-9_+-]+\Z")


def kind(target: str) -> str:
    """The kind of a target name: qubit (q), mode (M1, M2), storage (S1..), joint (M1+M2), setup (""), row (else)."""
    if target == "":
        return "setup"
    if target == "q":
        return "qubit"
    if target == JOINT_TARGET:
        return "joint"
    if re.fullmatch(r"M\d+", target):
        return "mode"
    if re.fullmatch(r"S\d+", target):
        return "storage"
    if _TARGET_RE.match(target):
        return "row"
    raise KeyError(f"{target!r} is not a target name")


def spec(target: str, key: str) -> Key:
    """The Key of `target:key`; KeyError if the schema has none."""
    for k in SCHEMA[kind(target)]:
        if k.regex.match(key):
            return k
    raise KeyError(f"{target or '(setup)'}:{key} is not in the key schema (mmlab/core/keys.py)")


def check(target: str, key: str, value):
    """-> value if `target:key` exists and `value` is valid for it; KeyError / ValueError otherwise."""
    return spec(target, key).check(value)


def is_legacy(target: str, key: str) -> bool:
    """A key of the v1 form (`mm.*` under ""), ignored by the native model."""
    return target == "" and key.split(".")[0] in LEGACY_ROOTS


# Keys renamed after the first native migration (their old value is in other units): a configuration that still holds
# one is refused, so a job never reads it silently. mmlab.migrate:storage_keys moves them.
RETIRED = {f"swap.bs_rate_coeffs_{s}": f"swap.rate_poly_{s}" for s in "ge"} | \
    {f"swap.freq_coeffs_{s}": f"swap.freq_poly_{s}" for s in "ge"} | \
    {f"swap.gain_range_{s}": f"swap.poly_range_{s}" for s in "ge"}


class StaleKeys(ValueError):
    """The configuration holds keys of an older native key shape (RETIRED)."""


def check_retired(values: dict) -> None:
    """StaleKeys if any target holds a RETIRED key with a value."""
    bad = sorted(f"{t}:{k}" for t, kv in values.items() if not str(t).startswith("@")
                 for k, v in (kv or {}).items() if k in RETIRED and v is not None)
    if bad:
        raise StaleKeys(f"this configuration holds keys of an older shape ({', '.join(bad[:4])}"
                        f"{' ...' if len(bad) > 4 else ''}): run the job mmlab.migrate:storage_keys on it first")


def validate(values: dict) -> tuple[dict, list[str]]:
    """-> (values without legacy keys and without None, [unknown 'target:key']). Raises ValueError on a bad value and
    StaleKeys on a key of an older shape (RETIRED)."""
    check_retired(values)
    out, unknown = {}, []
    for target, kv in values.items():
        if target.startswith("@"):
            continue
        for key, value in (kv or {}).items():
            if value is None or is_legacy(target, key):
                continue
            try:
                k = spec(target, key)
            except KeyError:
                unknown.append(f"{target}:{key}")
                continue
            out.setdefault(target, {})[key] = k.check(value)
    return out, unknown


def prefix_conflicts(keys) -> list[tuple[str, str]]:
    """Pairs (a, b) where key a is a dotted prefix of key b: labdev's ctx.device() nests dotted keys, so both cannot
    exist in one target."""
    ks = sorted(keys)
    return [(a, b) for a in ks for b in ks if b.startswith(a + ".")]


KIND_TITLES = {"qubit": "`q` (the qubit and its readout)", "mode": "`M1`, `M2` (manipulate modes)",
               "storage": "`S1`..`S7` (storage modes)", "joint": f"`{JOINT_TARGET}` (joint M1/M2 tables)",
               "row": "swap-dataset rows (`M1-S1`.., `M2-S1`.., `M1-D2`, `M1-C`, ...; the rows `M1`, `M2` are on the "
                      "mode targets)",
               "setup": '`""` (the whole setup)'}


def markdown_tables() -> str:
    """The schema as Markdown tables, one per target kind (the tables in docs/labdev/keys.md are this text)."""
    out = []
    for kd, title in KIND_TITLES.items():
        out += [f"### {title}", "", "| key | unit | type | notes |", "|---|---|---|---|"]
        for k in SCHEMA[kd]:
            if kd == "mode" and k in SWAP_ROW:
                continue
            notes = [k.doc]
            if k.lo is not None or k.hi is not None:
                notes.append(f"range [{'' if k.lo is None else k.lo}, {'' if k.hi is None else k.hi}]")
            if k.choices:
                notes.append("one of " + ", ".join(k.choices))
            if k.default is not None:
                notes.append(f"default {k.default}")
            if k.qmeas:
                notes.append("qmeas name")
            if k.v1:
                notes.append("**v1 pass-through**")
            out.append(f"| `{k.pattern}` | {k.unit or '-'} | {k.type} | {'; '.join(n for n in notes if n)} |")
        if kd == "mode":
            out.append("| `swap.*`, `joint_parity.*`, `floquet.*` | | | the keys of a swap-dataset row (below) |")
        out.append("")
    return "\n".join(out)
