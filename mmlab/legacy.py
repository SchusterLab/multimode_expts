"""Native keys <-> the v1 cfg, for the ports that are not yet replaced (docs/labdev/keys.md, rebuild.md decision 2).

    cfg = to_v1(values, wiring)          # native {target: {key: value}} -> the v1 cfg AttrDict the ports take
    values = native(cfg)                 # a v1 cfg (with its swap datasets) -> native {target: {key: value}}
    from_v1(changed_leaves, dataset_changes) -> [(target, key, value)]

`to_v1` builds the same shape `mmlab.config` builds from the `mm.*` values: the hardware config tree with one-element
lists, `hw.soc` from the setup's wiring, and the two swap datasets (`cfg.device.storage._ds_storage`, `_ds_floquet`)
held in memory (no CSV file). Gains go back to v1 DAC units: v1 = fraction x 32766, the exact inverse of
fraction = v1 / 32766 (the register value is the same, mmlab/hw.py); a v1 integer comes back as the same integer, a
non-integer as the float with the same fraction (the original, unless two neighbouring floats share one fraction).
`readout.trig_offset` (us) goes back to tProc v1 cycles the same way (x 430.08).

What does not carry over: `mm.multiphoton.*` (configs/multiphoton_config.yml; MMProgramV2.multiphoton_cfg and
LabdevStation.multimode_cfg were set from it and read by nothing; both are gone), the datasets' `last_update` column (labdev's value
history replaces it; read by nothing), and the v1 `hw.soc` (the wiring is the setup's `mm_hw`). Empty dataset cells
(NaN or '') are no key.

AttrDict and the v1 dataset classes appear here and nowhere under mmlab/core. This module goes when the last port does.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import re
from collections.abc import Iterable
from typing import Any

import numpy as np

from slab import AttrDict

from .core import keys as K
from .core.device import is_native  # noqa: F401  (re-exported: the station asks here)

V1_TPROC_MHZ = 430.08       # mmlab/hw.py


# ---- exact linear conversions --------------------------------------------------------------------------------------
class Linear:
    """native = v1 / scale (op "div") or v1 * scale (op "mul"); `back` is the exact inverse: the v1 value whose
    forward conversion gives the native value, an integer when one does."""

    def __init__(self, scale: float, op: str = "div"):
        self.scale, self.op = float(scale), op

    def fwd(self, v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"not a number: {v!r}")
        return float(v) / self.scale if self.op == "div" else float(v) * self.scale

    def back(self, n):
        n = float(n)
        y = n * self.scale if self.op == "div" else n / self.scale
        r = round(y)
        if self.fwd(r) == n:
            return int(r)
        cands, up, down = [y], y, y
        for _ in range(4):
            up, down = math.nextafter(up, math.inf), math.nextafter(down, -math.inf)
            cands += [up, down]
        for c in cands:
            if self.fwd(c) == n:
                return c
        raise ValueError(f"no v1 value converts to {n!r} ({self.op} {self.scale})")


GAIN = Linear(K.MAXV)
TRIG = Linear(V1_TPROC_MHZ)
PER_GAIN = Linear(K.MAXV, "mul")          # gain_to_alpha: alpha per DAC unit -> alpha per full scale


class Elementwise:
    """A conversion applied to each element of a list."""

    def __init__(self, conv: Linear):
        self.conv = conv

    def fwd(self, v):
        return [self.conv.fwd(x) for x in v]

    def back(self, n):
        return [self.conv.back(x) for x in n]


class Poly:
    """A polynomial in np.polyval order (highest power first) in the v1 DAC gain -> the same polynomial in the gain
    fraction: the coefficient of power p is multiplied by 32766**p (exact inverse per coefficient, as Linear)."""

    def fwd(self, v):
        n = len(v)
        return [Linear(float(K.MAXV) ** (n - 1 - i), "mul").fwd(c) for i, c in enumerate(v)]

    def back(self, v):
        n = len(v)
        return [Linear(float(K.MAXV) ** (n - 1 - i), "mul").back(c) for i, c in enumerate(v)]


POLY = Poly()


# ---- the hardware config tree --------------------------------------------------------------------------------------
W = True                    # the v1 leaf is a one-element list (indexed by qubit)
_QUBIT_PULSES = {"pi_ge": "pi", "hpi_ge": "hpi", "pi_ef": "pi_ef", "hpi_ef": "hpi_ef", "pi_ge_broadband": "pi_broadband",
                 "slow_pi_ge": "slow_pi", "very_slow_pi_ge": "very_slow_pi", "very_slow_hpi_ge": "very_slow_hpi"}
_PULSE_FIELDS = {"gain": ("gain", GAIN), "sigma": ("sigma", None), "length": ("flat", None), "type": ("shape", None),
                 "frequency": ("freq", None)}

# v1 path (under the hardware root) -> (target, key, wrapped in a one-element list, conversion)
SIMPLE: dict[str, tuple[str, str, bool, Any]] = {
    "device.qubit.f_ge": ("q", "qubit.f_ge", W, None),
    "device.qubit.f_ef": ("q", "qubit.f_ef", W, None),
    "device.qubit.T1": ("q", "qubit.T1", W, None),
    "device.qubit.T1_ef": ("q", "qubit.T1_ef", W, None),
    "device.qubit.ramp_sigma": ("q", "qubit.ramp_sigma", W, None),
    "device.qubit.ramp_sigma_num": ("q", "qubit.ramp_sigma_num", W, None),
    **{f"device.qubit.pulses.{v1}.{f}": ("q", f"qubit.{stem}_{nf}", W, conv)
       for v1, stem in _QUBIT_PULSES.items() for f, (nf, conv) in _PULSE_FIELDS.items()},
    "device.readout.frequency": ("q", "readout.freq", W, None),
    "device.readout.gain": ("q", "readout.gain", W, GAIN),
    "device.readout.phase": ("q", "readout.phase", W, None),
    "device.readout.readout_length": ("q", "readout.length", W, None),
    "device.readout.trig_offset": ("q", "readout.trig_offset", W, TRIG),
    "device.readout.threshold": ("q", "readout.threshold", W, None),
    "device.readout.threshold_list": ("q", "readout.threshold_list", False, None),
    "device.readout.Ig": ("q", "readout.Ig", W, None),
    "device.readout.Ie": ("q", "readout.Ie", W, None),
    "device.readout.relax_delay": ("q", "readout.relax_delay", W, None),
    "device.readout.confusion_matrix_without_reset": ("q", "readout.confusion.plain", False, None),
    "device.readout.confusion_matrix_with_reset": ("q", "readout.confusion.reset", False, None),
    "device.readout.confusion_matrix_with_active_reset": ("q", "readout.confusion.active_reset", False, None),
    "device.readout.man1_drive_list": ("q", "readout.man1_drive_list", False, None),
    "device.readout.man2_drive_list": ("q", "readout.man2_drive_list", False, None),
    "device.active_reset.qubit_ge": ("q", "active_reset.qubit_ge", False, None),
    "device.active_reset.qubit_ef": ("q", "active_reset.qubit_ef", False, None),
    "device.active_reset.M_lossy": ("q", "active_reset.M_lossy", False, None),
    "device.active_reset.relax_delay": ("q", "active_reset.relax_delay", W, None),
    "hw.yoko_coupler.current": ("", "coupler.current", False, None),
    "device.manipulate.ramp_sigma": ("", "manipulate.ramp_sigma", False, None),
    "device.storage.ramp_sigma": ("", "storage.ramp_sigma", False, None),
    "aliases.soc": ("", "v1.aliases.soc", False, None),
    "device.multiphoton_config.file": ("", "v1.multiphoton_config.file", False, None),
}
SIMPLE_BACK = {(t, k): (path, wrap, conv) for path, (t, k, wrap, conv) in SIMPLE.items()}

# device.manipulate.<v1> lists by mode: element i -> target M<i+1>
BY_MODE = {"f_ge": ("freq", None), "chi_ge": ("chi_ge", None), "chi_ef": ("chi_ef", None), "kerr": ("kerr", None),
           "alpha_scale": ("alpha_scale", None), "displace_sigma": ("displace_sigma", None),
           "freq_to_alpha": ("freq_to_alpha", None), "gain_to_alpha": ("gain_to_alpha", PER_GAIN),
           "revival_stark_shift": ("revival_stark_shift", None), "revival_time": ("revival_time", None),
           "revival_time_fast": ("revival_time_fast", None)}
BY_MODE_BACK = {nk: (v1, conv) for v1, (nk, conv) in BY_MODE.items()}
_LADDER = {"gn-en": "g{n}-e{n}", "en-fn": "e{n}-f{n}", "fn-gn+1": "f{n}-g{m}"}
_TABLE_FIELDS = {"frequency": ("freq", None), "gain": ("gain", GAIN), "length": ("length", None),
                 "sigma": ("sigma", None), "type": ("shape", None)}
_TABLE_BACK = {nf: (v1, conv) for v1, (nf, conv) in _TABLE_FIELDS.items()}
_OC_FIELDS = {"filename": ("file", None), "frequency": ("freq", None), "gain": ("gain", Elementwise(GAIN)),
              "phase": ("phase", None)}
_OC_BACK = {nf: (v1, conv) for v1, (nf, conv) in _OC_FIELDS.items()}
JOINT = K.JOINT_TARGET


class Unmapped(ValueError):
    """A v1 leaf or a native key that the mapping does not know (nothing is dropped silently)."""


def _fwd(conv, v):
    return v if conv is None else conv.fwd(v)


def _back(conv, v):
    return v if conv is None else conv.back(v)


def _ladder_name(trans: str, n: int) -> str:
    return _LADDER[trans].format(n=n, m=n + 1)


def _ladder_parse(name: str) -> tuple[str, int]:
    for trans, pat in (("gn-en", r"g(\d+)-e(\d+)"), ("en-fn", r"e(\d+)-f(\d+)"), ("fn-gn+1", r"f(\d+)-g(\d+)")):
        m = re.fullmatch(pat, name)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if b == a + (trans == "fn-gn+1"):
                return trans, a
    raise Unmapped(f"M1 ladder transition {name!r} is not g<n>-e<n>, e<n>-f<n> or f<n>-g<n+1>")


def leaf_to_native(path: str, value) -> list[tuple[str, str, Any]]:
    """One v1 leaf of the hardware config (dotted path from its root, e.g. "device.qubit.f_ge"; lists are leaves)
    -> the native (target, key, value) it lands on. A list by mode or by photon number gives one entry per element."""
    if path in SIMPLE:
        t, k, wrap, conv = SIMPLE[path]
        if wrap:
            if not (isinstance(value, list) and len(value) == 1):
                raise Unmapped(f"{path}: a one-element list expected, got {value!r}")
            value = value[0]
        return [(t, k, _fwd(conv, value))]
    p = path.split(".")
    if path.startswith("hw.soc.") or path == "hw.soc":
        return []                                       # the wiring is the setup's mm_hw, not a value
    if p[:2] == ["device", "manipulate"] and len(p) == 3 and p[2] in BY_MODE:
        nk, conv = BY_MODE[p[2]]
        return [(f"M{i + 1}", nk, _fwd(conv, v)) for i, v in enumerate(_list(path, value))]
    if path == "device.storage.idling_freq":
        return [(f"S{i + 1}", "idling_freq", v) for i, v in enumerate(_list(path, value))]
    if path == "device.storage.idling_phase":
        return [(f"S{i + 1}", f"idling_phase.S{j + 1}", v) for i, row in enumerate(_list(path, value))
                for j, v in enumerate(_list(path, row))]
    if p[:2] == ["device", "multiphoton"] and len(p) == 5 and p[3] in _LADDER and p[4] in _TABLE_FIELDS:
        nf, conv = _TABLE_FIELDS[p[4]]
        return [("M1", f"ladder.{_ladder_name(p[3], n)}.{p[2]}.{nf}", _fwd(conv, v))
                for n, v in enumerate(_list(path, value))]
    if p[:2] == ["device", "multiphoton_joint"] and len(p) == 6 and p[4] in _TABLE_FIELDS:
        nf, conv = _TABLE_FIELDS[p[4]]
        return [(JOINT, f"joint.{p[2]}.{p[3]}.{nf}.{p[5]}", _fwd(conv, value))]
    if p[:2] == ["device", "optimal_control"] and len(p) == 5 and p[4] in _OC_FIELDS:
        nf, conv = _OC_FIELDS[p[4]]
        return [("", f"optimal_control.{p[2]}.{p[3]}.{nf}", _fwd(conv, value))]
    if p[0] == "data_management" and len(p) == 2:
        return [("", f"v1.data_management.{p[1]}", value)]
    raise Unmapped(f"v1 leaf {path} has no native key (mmlab/legacy.py)")


def _list(path, v) -> list:
    if not isinstance(v, list):
        raise Unmapped(f"{path}: a list expected, got {v!r}")
    return v


def key_to_v1(target: str, key: str, value) -> tuple[str, tuple[int, ...], Any]:
    """One native key -> (v1 path, list indices into that leaf, v1 value). Indices () mean the whole leaf."""
    if (target, key) in SIMPLE_BACK:
        path, wrap, conv = SIMPLE_BACK[(target, key)]
        return path, ((0,) if wrap else ()), _back(conv, value)
    kd = K.kind(target)
    p = key.split(".")
    if kd == "mode" and key in BY_MODE_BACK:
        v1, conv = BY_MODE_BACK[key]
        return f"device.manipulate.{v1}", (int(target[1:]) - 1,), _back(conv, value)
    if kd == "mode" and p[0] == "ladder" and len(p) == 4 and target == "M1" and p[3] in _TABLE_BACK:
        trans, n = _ladder_parse(p[1])
        v1, conv = _TABLE_BACK[p[3]]
        return f"device.multiphoton.{p[2]}.{trans}.{v1}", (n,), _back(conv, value)
    if kd == "storage" and key == "idling_freq":
        return "device.storage.idling_freq", (int(target[1:]) - 1,), value
    if kd == "storage" and p[0] == "idling_phase" and len(p) == 2 and re.fullmatch(r"S\d+", p[1]):
        return "device.storage.idling_phase", (int(target[1:]) - 1, int(p[1][1:]) - 1), value
    if kd == "joint" and p[0] == "joint" and len(p) == 5 and p[3] in _TABLE_BACK:
        v1, conv = _TABLE_BACK[p[3]]
        return f"device.multiphoton_joint.{p[1]}.{p[2]}.{v1}.{p[4]}", (), _back(conv, value)
    if kd == "setup" and p[0] == "optimal_control" and len(p) == 4 and p[3] in _OC_BACK:
        v1, conv = _OC_BACK[p[3]]
        return f"device.optimal_control.{p[1]}.{p[2]}.{v1}", (), _back(conv, value)
    if kd == "setup" and p[:2] == ["v1", "data_management"] and len(p) == 3:
        return f"data_management.{p[2]}", (), value
    raise Unmapped(f"{target or '(setup)'}:{key} has no v1 leaf (mmlab/legacy.py)")


def _leaves(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _leaves(v, f"{prefix}.{k}" if prefix else str(k))
    else:
        yield prefix, node


def hardware_to_native(hw: dict) -> list[tuple[str, str, Any]]:
    """The v1 hardware config tree (plain dicts and lists, no `_` entries) -> native (target, key, value)."""
    out = []
    for path, value in _leaves(hw):
        if any(part.startswith("_") for part in path.split(".")):
            continue
        out += leaf_to_native(path, value)
    return out


def native_to_hardware(values: dict) -> dict:
    """Native {target: {key: value}} -> the v1 hardware tree (without hw.soc). Keys with no v1 leaf (the dataset
    rows, new native keys) are not part of the tree."""
    tree: dict = {}
    for target, kv in values.items():
        for key, value in kv.items():
            if value is None or _is_dataset_key(target, key) or K.is_legacy(target, key) or key in _NATIVE_ONLY or \
                    (K.kind(target), key) in _NATIVE_ONLY_BY_KIND:
                continue
            path, idx, v1 = key_to_v1(target, key, value)
            _put(tree, path, idx, v1)
    for path, leaf in _leaves(tree):
        if isinstance(leaf, list) and _holes(leaf):
            raise Unmapped(f"{path}: native values leave a gap in the v1 list {leaf!r}")
    return tree


_NATIVE_ONLY = {"mmlab.schema", "active_reset.settle", "active_reset.margin", "active_reset.wait", "qubit.T2r", "qubit.T2e",
                "readout.confusion.sequential", "readout.confusion.sequential_modes"}
_NATIVE_ONLY_BY_KIND = {("storage", "freq")}      # (target kind, key): no v1 value (swap.ramp_sigma: a dataset key)


def _holes(v) -> bool:
    return any(x is _HOLE or (isinstance(x, list) and _holes(x)) for x in v)


_HOLE = object()


def _put(tree: dict, path: str, idx: tuple[int, ...], value):
    *parents, last = path.split(".")
    node = tree
    for p in parents:
        node = node.setdefault(p, {})
    if not idx:
        node[last] = value
        return
    lst = node.setdefault(last, [])
    for depth, i in enumerate(idx):
        while len(lst) <= i:
            lst.append(_HOLE if depth == len(idx) - 1 else [])
        if depth == len(idx) - 1:
            lst[i] = value
        else:
            if lst[i] is _HOLE:
                lst[i] = []
            lst = lst[i]


# ---- the swap datasets ---------------------------------------------------------------------------------------------
STORAGE_COLUMNS = ["stor_name", "freq (MHz)", "precision (MHz)", "pi (mus)", "h_pi (mus)", "gain (DAC units)",
                   "last_update", "bs_rate_coeffs_g", "bs_rate_coeffs_e", "freq_coeffs_g", "freq_coeffs_e",
                   "gain_range_g", "gain_range_e", "joint_parity", "dr_ac_stark_rate", "dr_jp_phase"]
STORAGE_ROWS = ["M1-S1", "M1-S2", "M1-S3", "M1-S4", "M1-S5", "M1-S6", "M1-S7", "M1-S8", "M1-S9", "M1-S10", "M1-S11",
                "M1-S12", "M1", "M2", "M2-S1", "M2-S2", "M2-S3", "M2-S4", "M2-S5", "M2-S6", "M2-S7", "M2-M1", "M1-D2",
                "M2-D2", "M1-C", "M1_ce", "M1-D1"]
FLOQUET_ROWS = [f"M1-S{i}" for i in range(1, 8)]
_STORAGE_COLS = {"freq (MHz)": ("swap.freq", None), "precision (MHz)": ("swap.precision", None),
                 "pi (mus)": ("swap.pi", None), "h_pi (mus)": ("swap.hpi", None),
                 "gain (DAC units)": ("swap.gain", GAIN), "dr_ac_stark_rate": ("swap.dr_ac_stark_rate", None)}
_STORAGE_JSON = {f"bs_rate_coeffs_{s}": (f"swap.rate_poly_{s}", POLY) for s in "ge"} | \
    {f"freq_coeffs_{s}": (f"swap.freq_poly_{s}", POLY) for s in "ge"} | \
    {f"gain_range_{s}": (f"swap.poly_range_{s}", Elementwise(GAIN)) for s in "ge"}
_JOINT_PARITY = ("freq", "gain", "length", "wait")
_FLOQUET_COLS = {"pi_frac": ("floquet.pi_frac", None), "freq (MHz)": ("floquet.freq", None),
                 "gain (DAC units)": ("floquet.gain", GAIN), "len (mus)": ("floquet.length", None),
                 "ramp_sigma (mus)": ("floquet.ramp_sigma", None), "gauss_n_sigma": ("floquet.gauss_n_sigma", None),
                 "waveform": ("floquet.waveform", None), "gauss_sigma (mus)": ("floquet.gauss_sigma", None)}
_PHASE_COL = re.compile(r"phase_from_(.+) \(deg\)\Z")
DROPPED_COLUMNS = ("last_update",)


def floquet_columns(rows: Iterable[str]) -> list[str]:
    return (["stor_name", "pi_frac", "freq (MHz)", "gain (DAC units)", "len (mus)", "ramp_sigma (mus)"]
            + [f"phase_from_{r} (deg)" for r in rows] + ["last_update", "gauss_n_sigma", "waveform", "gauss_sigma (mus)"])


def _empty(v) -> bool:
    return v is None or (isinstance(v, str) and v == "") or (isinstance(v, float) and math.isnan(v))


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


def cell_to_native(dataset: str, row: str, column: str, value) -> list[tuple[str, str, Any]]:
    """One cell of a v1 swap dataset ("storage" or "floquet") -> native (target, key, value); empty -> []."""
    value = _py(value)
    if column in DROPPED_COLUMNS or _empty(value):
        return []
    if dataset == "storage":
        if column in _STORAGE_COLS:
            k, conv = _STORAGE_COLS[column]
            return [(row, k, _fwd(conv, value))]
        if column in _STORAGE_JSON:
            v = json.loads(value) if isinstance(value, str) else value
            k, conv = _STORAGE_JSON[column]
            return [] if v == [] else [(row, k, conv.fwd(v))]
        if column == "joint_parity":
            v = json.loads(value) if isinstance(value, str) else value
            if v == []:
                return []
            if len(v) != 4:
                raise Unmapped(f"{row} joint_parity {value!r}: [freq, gain, length, wait] expected")
            return [(row, f"joint_parity.{n}", GAIN.fwd(x) if n == "gain" else x) for n, x in zip(_JOINT_PARITY, v)]
        if column == "dr_jp_phase":
            v = json.loads(value) if isinstance(value, str) else value
            return [(row, f"swap.dr_jp_phase.{pair}", x) for pair, x in (v or {}).items()]
    elif dataset == "floquet":
        if column in _FLOQUET_COLS:
            k, conv = _FLOQUET_COLS[column]
            return [(row, k, _fwd(conv, value))]
        m = _PHASE_COL.match(column)
        if m:
            return [(row, f"floquet.phase_from.{m.group(1)}", value)]
    raise Unmapped(f"{dataset} swap dataset column {column!r} has no native key (mmlab/legacy.py)")


def dataset_to_native(dataset: str, df) -> list[tuple[str, str, Any]]:
    index = df.columns[0]
    out = []
    for _, rec in df.iterrows():
        row = str(rec[index])
        for col in df.columns[1:]:
            out += cell_to_native(dataset, row, col, rec[col])
    return out


def _is_dataset_key(target: str, key: str) -> bool:
    return key.split(".")[0] in ("swap", "joint_parity", "floquet")


def _fmt(v) -> str:
    if _empty(v):
        return ""
    if isinstance(v, float):
        return repr(v)
    return str(v)


def storage_text(values: dict) -> str:
    rows = STORAGE_ROWS + sorted(t for t, kv in values.items() if t not in STORAGE_ROWS and any(
        k.split(".")[0] in ("swap", "joint_parity") for k in kv))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(STORAGE_COLUMNS)
    back = {k: (c, conv) for c, (k, conv) in _STORAGE_COLS.items()}
    for row in rows:
        kv = {k: v for k, v in (values.get(row) or {}).items() if v is not None}
        cells = {c: "" for c in STORAGE_COLUMNS}
        cells["stor_name"] = row
        for k, (c, conv) in back.items():
            if k in kv:
                cells[c] = _fmt(_back(conv, kv[k]))
        for c, (k, conv) in _STORAGE_JSON.items():
            if k in kv:
                cells[c] = json.dumps(conv.back(kv[k]))
        if any(f"joint_parity.{n}" in kv for n in _JOINT_PARITY):
            jp = [kv.get(f"joint_parity.{n}") for n in _JOINT_PARITY]
            if any(x is None for x in jp):
                raise Unmapped(f"{row}: joint_parity needs all of {_JOINT_PARITY}")
            jp[1] = GAIN.back(jp[1])
            cells["joint_parity"] = json.dumps(jp)
        jpp = {k.split(".", 2)[2]: v for k, v in kv.items() if k.startswith("swap.dr_jp_phase.")}
        if jpp:
            cells["dr_jp_phase"] = json.dumps(jpp)
        w.writerow([cells[c] for c in STORAGE_COLUMNS])
    return buf.getvalue()


def floquet_text(values: dict) -> str:
    rows = FLOQUET_ROWS + sorted(t for t, kv in values.items() if t not in FLOQUET_ROWS and any(
        k.startswith("floquet.") for k in kv))
    cols = floquet_columns(rows)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    back = {k: (c, conv) for c, (k, conv) in _FLOQUET_COLS.items()}
    for row in rows:
        kv = {k: v for k, v in (values.get(row) or {}).items() if v is not None}
        cells = {c: "" for c in cols}
        cells["stor_name"] = row
        for k, (c, conv) in back.items():
            if k in kv:
                cells[c] = _fmt(_back(conv, kv[k]))
        for r in rows:
            k = f"floquet.phase_from.{r}"
            if k in kv:
                cells[f"phase_from_{r} (deg)"] = _fmt(kv[k])
        extra = [k for k in kv if k.startswith("floquet.phase_from.") and k.split(".", 2)[2] not in rows]
        if extra:
            raise Unmapped(f"{row}: {extra} name rows the Floquet dataset does not have")
        w.writerow([cells[c] for c in cols])
    return buf.getvalue()


def datasets_from_text(storage_csv: str, floquet_csv: str):
    """The two v1 dataset objects, held in memory (no file is read or written)."""
    from experiments.dataset import FloquetStorageSwapDataset, StorageManSwapDataset
    out = (StorageManSwapDataset("storage_swap.csv", text=storage_csv),
           FloquetStorageSwapDataset("floquet_swap.csv", text=floquet_csv))
    for ds in out:
        # pandas >= 3 reads text columns as its string dtype, and MMDataset.update_value writes datetime.now() into
        # `last_update`, which that dtype refuses (TypeError). The repository pins pandas < 3; labdev's environment
        # may have 3.x. An object column takes both.
        if "last_update" in ds.df.columns:
            ds.df["last_update"] = ds.df["last_update"].astype(object)
    return out


# ---- the whole cfg -------------------------------------------------------------------------------------------------
def _group(triples) -> dict:
    out: dict = {}
    for t, k, v in triples:
        d = out.setdefault(t, {})
        if k in d:
            raise Unmapped(f"two v1 values land on {t or '(setup)'}:{k}")
        d[k] = v
    return out


def native(cfg) -> dict:
    """A v1 cfg (mmlab.config / to_v1: hardware tree, hw.soc, the two datasets attached) -> native values
    {target: {key: value}}, with "":mmlab.schema. Every value is checked against the key schema."""
    hw = _plain({k: v for k, v in cfg.items() if not str(k).startswith("_")})
    storage = hw.get("device", {}).get("storage", {})
    for k in [k for k in storage if str(k).startswith("_")]:
        storage.pop(k)
    triples = hardware_to_native(hw)
    ds_s, ds_f = cfg["device"]["storage"]["_ds_storage"], cfg["device"]["storage"]["_ds_floquet"]
    triples += dataset_to_native("storage", ds_s.df) + dataset_to_native("floquet", ds_f.df)
    triples.append(("", "mmlab.schema", K.SCHEMA_NAME))
    out = _group(triples)
    for t, kv in out.items():
        for k, v in kv.items():
            K.check(t, k, v)
    return out


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return _py(x)


def to_v1(values: dict, wiring: dict | None) -> AttrDict:
    """Native values {target: {key: value}} -> the v1 cfg AttrDict the ports take (mmlab.config's shape): the hardware
    tree, `hw.soc` = the setup's wiring (mm_hw), the swap datasets in memory. Refuses (keys.StaleKeys) a configuration
    with keys of an older native shape: run mmlab.migrate:storage_keys on it first."""
    K.check_retired(values)
    tree = native_to_hardware(values)
    tree.setdefault("hw", {})["soc"] = copy.deepcopy(dict(wiring or {}))
    cfg = AttrDict(tree)
    ds_s, ds_f = datasets_from_text(storage_text(values), floquet_text(values))
    cfg.device.storage._ds_storage = ds_s
    cfg.device.storage._ds_floquet = ds_f
    cfg._v2_report = {"source": "setup description"}
    return cfg


def from_v1(changed_leaves, dataset_changes=()) -> list[tuple[str, str, Any]]:
    """What a port changed, in native keys: `changed_leaves` [(v1 path, value)] with paths as mmlab.jobs.changed_leaves
    gives them ("device.qubit.f_ge"); `dataset_changes` [("storage" | "floquet", row, column, value)]. An emptied
    dataset cell gives (target, key, None)."""
    out = []
    for path, value in changed_leaves:
        out += leaf_to_native(path, _plain(value))
    for ds, row, col, value in dataset_changes:
        if col in DROPPED_COLUMNS:
            continue
        if not _empty(_py(value)):
            out += cell_to_native(ds, row, col, value)
        elif col == "joint_parity":
            out += [(row, f"joint_parity.{n}", None) for n in _JOINT_PARITY]
        elif col == "dr_jp_phase":
            raise Unmapped(f"{row} dr_jp_phase emptied: its keys are not known from the new value; use diff()")
        else:
            out += [(t, k, None) for t, k, _ in cell_to_native(ds, row, col, "x" if col == "waveform" else
                                                               "[0]" if col in _STORAGE_JSON else 0.0)]
    return out


def diff(before: dict, after: dict) -> list[tuple[str, str, Any]]:
    """[(target, key, new value)] for every key that changed; a key that went away gives None."""
    out = []
    for t in sorted(set(before) | set(after)):
        a, b = before.get(t) or {}, after.get(t) or {}
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k) or (k in a) != (k in b):
                out.append((t, k, b.get(k)))
    return out


def values_from_mm(mm: dict) -> dict:
    """The `mm` values of a configuration in the v1 form (mmlab/config.py: hardware tree, CSV texts) -> native values.
    `mm.multiphoton` is dropped (dead)."""
    cfg = AttrDict(copy.deepcopy(mm["hardware"]))
    ds_s, ds_f = datasets_from_text(mm["storage_swap_csv"], mm["floquet_swap_csv"])
    cfg.device.storage._ds_storage = ds_s
    cfg.device.storage._ds_floquet = ds_f
    return native(cfg)


def mismatches(x, y) -> list:
    """Where two v1 cfgs differ, leaf by leaf (hardware tree without hw.soc) and cell by cell (the two datasets,
    without last_update; empty is empty whether NaN or ''; JSON cells compared parsed). Empty: the same to a port."""
    def leaves(n, p=""):
        if isinstance(n, dict):
            for k, v in n.items():
                if not str(k).startswith("_"):
                    yield from leaves(v, f"{p}.{k}" if p else str(k))
        else:
            yield p, _plain(n)

    def cells(ds) -> dict:
        idx, out = ds.df.columns[0], {}
        for _, r in ds.df.iterrows():
            for c in ds.df.columns[1:]:
                v = _py(r[c])
                if c in DROPPED_COLUMNS or _empty(v):
                    continue
                out[(r[idx], c)] = json.loads(v) if isinstance(v, str) and v[:1] in "[{" else v

        return out
    lx = {k: v for k, v in leaves(dict(x)) if not k.startswith("hw.soc")}
    ly = {k: v for k, v in leaves(dict(y)) if not k.startswith("hw.soc")}
    out = [(k, lx.get(k), ly.get(k)) for k in sorted(set(lx) | set(ly)) if k not in lx or k not in ly or lx[k] != ly[k]]
    for attr in ("_ds_storage", "_ds_floquet"):
        cx, cy = cells(x["device"]["storage"][attr]), cells(y["device"]["storage"][attr])
        out += [(f"{attr}{k}", cx.get(k), cy.get(k)) for k in sorted(set(cx) | set(cy), key=str)
                if k not in cx or k not in cy or cx[k] != cy[k]]
    return out
