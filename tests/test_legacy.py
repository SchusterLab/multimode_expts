"""mmlab/legacy.py: native keys <-> the v1 cfg the ports take.

Round trip on every pinned config set (tests/data/config_set) and on the calibrated bias branches of bf5
(tests/data/labdev_config: flux-0.15mA, flux-0.40mA, flux-0.45mA as stored on 2026-12-17): to_v1(native(x)) == x for
every leaf of the hardware tree and every cell of the two swap datasets (except `last_update`, dropped), and every v1
value lands on exactly one native key (and comes back from it). Exact conversions are checked with known numbers.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from mmlab import config, legacy
from mmlab.core import keys as K

DATA = Path(__file__).parent / "data" / "labdev_config"
BRANCHES = ("flux-0.15mA", "flux-0.40mA", "flux-0.45mA")
PINNED = tuple(json.loads((Path(__file__).parent / "data" / "config_set" / "SETS.json").read_text()))


def _nest(flat: dict) -> dict:
    out: dict = {}
    for k, v in flat.items():
        *p, last = k.split(".")
        n = out
        for x in p:
            n = n.setdefault(x, {})
        n[last] = v
    return out


def branch(name: str):
    fx = json.loads((DATA / f"bf5-{name}.json").read_text())
    mm = _nest({k[3:]: v for k, v in fx["values"][""].items() if k.startswith("mm.")})
    return mm, fx["mm_hw"]


def v1_cfgs():
    for s in PINNED:
        x = config.pinned(s)
        yield s, x, x.hw.soc
    for b in BRANCHES:
        mm, wiring = branch(b)
        yield b, config.from_values({"mm": mm}, wiring), wiring


CFGS = {name: (x, w) for name, x, w in v1_cfgs()}


def _leaves(n, p=""):
    if isinstance(n, dict):
        for k, v in n.items():
            if not str(k).startswith("_"):
                yield from _leaves(v, f"{p}.{k}" if p else str(k))
    else:
        yield p, n


def _cells(ds) -> dict:
    idx, out = ds.df.columns[0], {}
    for _, r in ds.df.iterrows():
        for c in ds.df.columns[1:]:
            v = legacy._py(r[c])
            if c == "last_update" or legacy._empty(v):
                continue
            out[(r[idx], c)] = json.loads(v) if isinstance(v, str) and v[:1] in "[{" else v
    return out


def _same(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float))
                                             and not isinstance(a, bool) and a == b)


@pytest.mark.parametrize("name", list(CFGS))
def test_round_trip_every_leaf_and_cell(name):
    x, wiring = CFGS[name]
    n = legacy.native(x)
    y = legacy.to_v1(n, wiring)
    lx = {k: v for k, v in _leaves(dict(x)) if not k.startswith("hw.soc")}
    ly = {k: v for k, v in _leaves(dict(y)) if not k.startswith("hw.soc")}
    assert lx.keys() == ly.keys()
    bad = [(k, lx[k], ly[k]) for k in lx if not _same(lx[k], ly[k])]
    assert not bad, bad[:5]
    for ds in ("_ds_storage", "_ds_floquet"):
        cx, cy = _cells(x.device.storage[ds]), _cells(y.device.storage[ds])
        assert cx.keys() == cy.keys(), ds
        assert not [k for k in cx if not _same(cx[k], cy[k])], ds
        assert list(x.device.storage[ds].df.iloc[:, 0]) == list(y.device.storage[ds].df.iloc[:, 0])   # row order
    assert y.hw.soc == dict(wiring) and "_multiphoton" not in y
    # a v1 integer gain comes back as that integer
    assert y.device.qubit.pulses.pi_ge.gain == x.device.qubit.pulses.pi_ge.gain
    assert isinstance(y.device.qubit.pulses.pi_ge.gain[0], int)
    assert legacy.native(y) == n                              # and native(to_v1(n)) == n


@pytest.mark.parametrize("name", list(CFGS))
def test_every_v1_value_lands_on_exactly_one_key(name):
    """Each v1 value (a leaf; an element of a list by mode or photon number; a dataset cell or a part of a JSON cell)
    gives its own native key, no two give the same key, and key_to_v1 sends each key back to its leaf."""
    x, _ = CFGS[name]
    hw = legacy._plain({k: v for k, v in x.items() if not str(k).startswith("_")})
    hw["device"]["storage"] = {k: v for k, v in hw["device"]["storage"].items() if not k.startswith("_")}
    seen = {}
    for path, value in _leaves(hw):
        got = legacy.leaf_to_native(path, value)
        if path.startswith("hw.soc"):
            assert got == []
            continue
        assert got, path
        for t, k, v in got:
            assert (t, k) not in seen, (path, seen.get((t, k)))
            seen[(t, k)] = path
            back, idx, v1 = legacy.key_to_v1(t, k, v)
            assert back == path
            leaf = value
            for i in idx:
                leaf = leaf[i]
            assert _same(v1, leaf), (t, k)
    for ds_name, attr in (("storage", "_ds_storage"), ("floquet", "_ds_floquet")):
        df = x.device.storage[attr].df
        for _, r in df.iterrows():
            for c in df.columns[1:]:
                for t, k, _ in legacy.cell_to_native(ds_name, r[df.columns[0]], c, r[c]):
                    assert (t, k) not in seen, (ds_name, c)
                    seen[(t, k)] = (ds_name, c)
    n = legacy.native(x)
    assert sum(len(kv) for kv in n.values()) == len(seen) + 1            # + "":mmlab.schema


def test_native_keys_are_in_the_schema_and_never_nest_into_each_other():
    for name, (x, _) in CFGS.items():
        n = legacy.native(x)
        good, unknown = K.validate(n)
        assert not unknown and good == n, name
        for t, kv in n.items():
            assert not K.prefix_conflicts(kv), (name, t)


def test_known_values_of_a_branch():
    """bf5 flux-0.40mA (config version 38d0e1b94baf): numbers read off the stored document by hand."""
    x, _ = CFGS["flux-0.40mA"]
    n = legacy.native(x)
    assert n["q"]["qubit.pi_gain"] == 6828 / 32766 and n["q"]["qubit.pi_sigma"] == 0.035
    assert n["q"]["qubit.pi_flat"] == 0.0 and n["q"]["qubit.pi_shape"] == "gauss"
    assert n["q"]["readout.trig_offset"] == 500 / 430.08 and n["q"]["readout.gain"] == 1720 / 32766
    assert n["q"]["readout.length"] == 1.5 and n["q"]["readout.relax_delay"] == 2500
    assert n["q"]["readout.confusion.reset"][0] == pytest.approx(0.99645, abs=1e-5)
    assert n["M1"]["freq"] == 4981.602672896113 and n["M2"]["freq"] == 5161.827472817564
    assert "chi_ge" in n["M1"] and "chi_ge" not in n["M2"]           # v1 list of one: M1 only
    assert n["M1"]["gain_to_alpha"] == 0.0012249799540102722 * 32766
    assert n["M1"]["ladder.f0-g1.pi.freq"] == 1997.3177966801109 and n["M1"]["ladder.f3-g4.pi.gain"] == 8000 / 32766
    assert n["M1"]["ladder.g0-e0.hpi.sigma"] == 0.02 and "ladder.f0-g1.hpi.freq" not in n["M1"]
    assert n["S4"]["idling_phase.S4"] == -154.122273 and n["S7"]["idling_freq"] == -2.935087792327744
    assert n["M1-S4"]["swap.freq"] == 878.812272823701 and n["M1-S4"]["swap.gain"] == 9686 / 32766
    assert n["M1-S1"]["joint_parity.gain"] == 3259 / 32766 and n["M1-S1"]["joint_parity.wait"] == 3.3374506190624142
    assert n["M1-S4"]["floquet.phase_from.M1-S2"] == -3.028798599114598 and n["M1-S4"]["floquet.pi_frac"] == 40
    assert n["M1+M2"]["joint.M2.pi.gain.0,0"] == 15000 / 32766
    assert n[""]["coupler.current"] == 0.0004 and n[""]["mmlab.schema"] == K.SCHEMA_NAME
    assert not any("last_update" in k for kv in n.values() for k in kv)


def test_multiphoton_yaml_is_dropped():
    """mm.multiphoton (configs/multiphoton_config.yml) is read by nothing on the labdev line: the native values do
    not carry it and the v1 cfg has none (MMProgramV2 no longer reads the YAML)."""
    mm, wiring = branch("flux-0.40mA")
    assert mm["multiphoton"]
    n = legacy.values_from_mm(mm)
    assert n == legacy.values_from_mm({k: v for k, v in mm.items() if k != "multiphoton"})
    cfg = legacy.to_v1(n, wiring)
    assert "_multiphoton" not in cfg


# ---- exact conversions ---------------------------------------------------------------------------------------------
def test_gain_conversion_is_exact_for_every_dac_integer():
    for g in range(-32766, 32767):
        f = legacy.GAIN.fwd(g)
        back = legacy.GAIN.back(f)
        assert back == g and isinstance(back, int)


def test_linear_inverse_on_floats():
    rng = random.Random(7)
    for conv in (legacy.GAIN, legacy.TRIG, legacy.PER_GAIN):
        for _ in range(20000):
            v = rng.uniform(-3e4, 3e4) if conv is not legacy.PER_GAIN else rng.uniform(-0.01, 0.01)
            assert conv.fwd(conv.back(conv.fwd(v))) == conv.fwd(v)
    assert legacy.TRIG.fwd(450) == pytest.approx(1.04631, abs=1e-5) and legacy.TRIG.back(450 / 430.08) == 450
    assert legacy.GAIN.fwd(32766) == 1.0 and legacy.GAIN.fwd(1720) == pytest.approx(0.0524934)


# ---- partial writes ------------------------------------------------------------------------------------------------
def test_from_v1_changed_leaves_and_cells():
    w = legacy.from_v1([("device.qubit.f_ge", [3563.1]), ("device.qubit.pulses.pi_ge.gain", [1234]),
                        ("device.manipulate.kerr", [-0.004, -0.005]), ("hw.yoko_coupler.current", 0.00015)],
                       [("storage", "M1-S4", "gain (DAC units)", np.int64(9000)),
                        ("storage", "M1-S4", "last_update", "2026-12-17 10:00:00"),
                        ("floquet", "M1-S5", "phase_from_M1-S4 (deg)", 1.5),
                        ("storage", "M1-S2", "joint_parity", "[512.4, 4000, 1.6, 3.3]"),
                        ("storage", "M1-S3", "freq_coeffs_g", float("nan")),
                        ("storage", "M1-S3", "joint_parity", "")])
    assert w == [("q", "qubit.f_ge", 3563.1), ("q", "qubit.pi_gain", 1234 / 32766), ("M1", "kerr", -0.004),
                 ("M2", "kerr", -0.005), ("", "coupler.current", 0.00015), ("M1-S4", "swap.gain", 9000 / 32766),
                 ("M1-S5", "floquet.phase_from.M1-S4", 1.5), ("M1-S2", "joint_parity.freq", 512.4),
                 ("M1-S2", "joint_parity.gain", 4000 / 32766), ("M1-S2", "joint_parity.length", 1.6),
                 ("M1-S2", "joint_parity.wait", 3.3), ("M1-S3", "swap.freq_poly_g", None),
                 *[("M1-S3", f"joint_parity.{n}", None) for n in ("freq", "gain", "length", "wait")]]


def test_diff_reports_changed_new_and_removed_keys():
    a = {"q": {"qubit.f_ge": 1.0, "qubit.T1": 5.0}, "M1-S4": {"swap.freq": 2.0}}
    b = {"q": {"qubit.f_ge": 1.5, "qubit.f_ef": 0.5}, "M1-S4": {"swap.freq": 2.0}}
    assert legacy.diff(a, b) == [("q", "qubit.T1", None), ("q", "qubit.f_ef", 0.5), ("q", "qubit.f_ge", 1.5)]


def test_a_port_change_round_trips_through_the_native_form():
    """What a port does to the v1 cfg (a list element, a dataset cell) becomes native keys, and to_v1 of the new
    native values shows the port's change."""
    x, wiring = CFGS["flux-0.40mA"]
    before = legacy.native(x)
    cfg = legacy.to_v1(before, wiring)
    cfg.device.manipulate.revival_time[1] = 1.7
    cfg.device.storage._ds_storage.update_freq("M1-S6", 1247.5)
    cfg.device.storage._ds_floquet.update_phase_from("M1-S7", "M1-S2", -2.0)
    after = legacy.native(cfg)
    assert legacy.diff(before, after) == [("M1-S6", "swap.freq", 1247.5), ("M1-S7", "floquet.phase_from.M1-S2", -2.0),
                                          ("M2", "revival_time", 1.7)]
    y = legacy.to_v1(after, wiring)
    assert y.device.manipulate.revival_time == [x.device.manipulate.revival_time[0], 1.7]
    assert y.device.storage._ds_storage.get_freq("M1-S6") == 1247.5


# ---- nothing is dropped silently -----------------------------------------------------------------------------------
def test_unknown_v1_leaves_and_columns_are_refused():
    with pytest.raises(legacy.Unmapped):
        legacy.leaf_to_native("device.qubit.f_gf", [1.0])
    with pytest.raises(legacy.Unmapped):
        legacy.leaf_to_native("device.qubit.f_ge", [1.0, 2.0])           # a second qubit: not this device
    with pytest.raises(legacy.Unmapped):
        legacy.cell_to_native("storage", "M1-S1", "new column", 1.0)
    with pytest.raises(legacy.Unmapped):
        legacy.key_to_v1("q", "readout.nonsense", 1.0)
    with pytest.raises(legacy.Unmapped):
        legacy.native_to_hardware({"M2": {"freq": 5161.8}})               # M1 missing: a gap in the v1 list
    with pytest.raises(legacy.Unmapped):
        legacy.cell_to_native("storage", "M1-S1", "joint_parity", "[1, 2]")


def test_back_on_non_integer_values():
    """The plain inverse misses one non-integer trig offset in ten by an ulp; `back` finds a value with the same native
    value, and the original itself whenever no neighbouring float shares that native value (division by 430.08 maps
    some float pairs to one float: such a pair is told apart by nobody, the register included)."""
    rng = random.Random(11)
    vs = [rng.uniform(0, 2000) for _ in range(5000)]
    bad = [v for v in vs if (v / 430.08) * 430.08 != v]
    assert len(bad) > 100
    for v in bad:
        b = legacy.TRIG.back(v / 430.08)
        assert b / 430.08 == v / 430.08 and abs(b - v) <= 2 * math.ulp(v)
        twins = [math.nextafter(v, math.inf), math.nextafter(v, -math.inf)]
        if not any(t / 430.08 == v / 430.08 for t in twins):
            assert b == v
    assert not math.isnan(legacy.GAIN.back(0.0))


# ---- storage keys (phase 3) -----------------------------------------------------------------------------------------
def test_swap_polynomials_are_in_the_gain_fraction():
    """The v1 polynomial of the rate vs DAC gain, evaluated at a DAC gain, equals the native polynomial at the same
    gain as a fraction (known truth on a made-up polynomial and real data: flux-0.15mA M1-S1), and the range is in
    fractions."""
    c = [2e-10, 3e-5, 0.004]
    nat = legacy.POLY.fwd(c)
    assert nat == pytest.approx([2e-10 * 32766 ** 2, 3e-5 * 32766, 0.004])
    assert legacy.POLY.back(nat) == c
    x, _ = CFGS["flux-0.15mA"]
    n = legacy.native(x)["M1-S1"]
    ds = x.device.storage._ds_storage
    for s in "ge":
        for dac in (3000, 5000, 9000):
            assert np.polyval(n[f"swap.rate_poly_{s}"], dac / 32766) == pytest.approx(
                ds.get_bs_rate_at_gain("M1-S1", dac, s), rel=1e-12)
            assert np.polyval(n[f"swap.freq_poly_{s}"], dac / 32766) == pytest.approx(
                ds.get_freq_at_gain("M1-S1", dac, s), rel=1e-12)
        lo, hi = ds.get_gain_range("M1-S1", s)
        assert n[f"swap.poly_range_{s}"] == [lo / 32766, hi / 32766]
    assert not any(k.startswith(("swap.bs_rate", "swap.freq_coeffs", "swap.gain_range")) for k in n)


def test_storage_freq_and_swap_ramp_sigma_are_native_only():
    """S<k>:freq and M1-S<k>:swap.ramp_sigma have no v1 value: to_v1 leaves them out, the rest is unchanged."""
    x, wiring = CFGS["flux-0.40mA"]
    n = legacy.native(x)
    more = {t: dict(kv) for t, kv in n.items()}
    more["S4"]["freq"] = 5860.0
    more["M1-S4"]["swap.ramp_sigma"] = 0.006
    assert not legacy.mismatches(legacy.to_v1(n, wiring), legacy.to_v1(more, wiring))
