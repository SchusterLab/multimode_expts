"""mmlab/core/keys.py and mmlab/core/device.py: the key schema, and the typed device with its qubit pulse factories.

Synthetic values with known answers, plus a real-data pin (bf5 config branch flux-0.40mA, tests/data/labdev_config,
through mmlab.legacy). Pure: nothing here needs qick or the v1 code, except the real-data pin.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mmlab.core import keys as K
from mmlab.core.device import Device, Missing, Wiring, is_native, values_of
from mmlab.core.pulse import CONST, Envelope, Pulse, Sweep

DATA = Path(__file__).parent / "data" / "labdev_config"

MM_HW = {"adcs": {"readout": {"ch": [0]}, "cavity_out": {"ch": [0]}},
         "dacs": {"qubit": {"ch": [2], "nyquist": [1], "type": ["full"]},
                  "readout": {"ch": [5], "nyquist": [1], "type": ["full"]},
                  "sideband": {"ch": [0], "nyquist": [1], "type": ["full"]},
                  "flux_low": {"ch": [1], "nyquist": [1], "type": ["full"]},
                  "flux_high": {"ch": [1], "nyquist": [1], "type": ["full"]},
                  "manipulate_in": {"ch": [3], "nyquist": [2], "type": ["full"]},
                  "storage_in": {"ch": [None], "nyquist": [2], "type": [None]}}}

Q = {"qubit.f_ge": 3563.0, "qubit.f_ef": 3419.5, "qubit.T1": 400.0,
     "qubit.pi_gain": 0.2, "qubit.pi_sigma": 0.035, "qubit.pi_flat": 0.0, "qubit.pi_shape": "gauss",
     "qubit.hpi_gain": 0.1, "qubit.hpi_sigma": 0.035, "qubit.hpi_shape": "gauss",
     "qubit.pi_ef_gain": 0.17, "qubit.pi_ef_sigma": 0.05, "qubit.pi_ef_flat": 0.3, "qubit.pi_ef_shape": "flat_top",
     "qubit.hpi_ef_gain": 0.085, "qubit.hpi_ef_sigma": 0.035, "qubit.hpi_ef_shape": "gauss",
     "readout.freq": 750.1, "readout.gain": 0.05, "readout.phase": 253.4, "readout.length": 1.5,
     "readout.trig_offset": 1.16, "readout.threshold": -2.16, "readout.relax_delay": 2500.0}


def values(**q):
    return {"q": {**Q, **q}, "": {"mmlab.schema": K.SCHEMA_NAME, "coupler.current": 0.0004}}


@pytest.fixture
def dev():
    return Device.from_values(values(), MM_HW, strict=True)


# ---- keys ----------------------------------------------------------------------------------------------------------
def test_target_kinds():
    assert [K.kind(t) for t in ("q", "M1", "M2", "S4", "M1+M2", "", "M1-S4", "M2-M1", "M1_ce", "S1-S3")] == \
        ["qubit", "mode", "mode", "storage", "joint", "setup", "row", "row", "row", "row"]
    with pytest.raises(KeyError):
        K.kind("q 1")


def test_qmeas_spelling_for_the_qubit_target():
    """Keys whose meaning is the same as in qubit-measurement's qmeas use its names (qmeas/experiments.py reads
    qubit.f_ge, qubit.pi_gain, qubit.pi_sigma, readout.freq/gain/length/trig_offset, writes readout.threshold; its fits read qubit.T2r and qubit.T2e)."""
    qmeas = {"qubit.f_ge", "qubit.f_ef", "qubit.T1", "qubit.T2r", "qubit.T2e", "qubit.pi_gain", "qubit.pi_sigma", "readout.freq", "readout.gain",
             "readout.length", "readout.trig_offset", "readout.threshold"}
    flagged = {k.pattern for k in K.QUBIT if k.qmeas}
    assert flagged == qmeas
    # qmeas's qubit.pi_length is a constant pulse at qubit.pi_length_gain: a different pulse, so not used here
    with pytest.raises(KeyError):
        K.spec("q", "qubit.pi_length")


def test_patterns_are_unique_and_have_no_prefix_conflicts():
    for kd, ks in K.SCHEMA.items():
        pats = [k.pattern for k in ks]
        assert len(pats) == len(set(pats)), kd
        assert not K.prefix_conflicts([p for p in pats if "<" not in p]), kd


def test_check_refuses_bad_values():
    assert K.check("q", "qubit.pi_gain", 0.2) == 0.2
    assert K.check("q", "qubit.pi_gain", None) is None
    for bad in (1.5, -1.01, float("nan"), True, "0.2", [0.2]):
        with pytest.raises(ValueError):
            K.check("q", "qubit.pi_gain", bad)
    with pytest.raises(ValueError):
        K.check("q", "qubit.pi_shape", "square")
    with pytest.raises(ValueError):
        K.check("q", "readout.length", -1.0)
    with pytest.raises(ValueError):
        K.check("", "coupler.current", 0.4)          # amperes: 0.4 A is a unit mistake
    with pytest.raises(KeyError):
        K.check("q", "qubit.pi_gian", 0.2)
    assert K.spec("M1", "ladder.f0-g1.pi.freq").unit == "MHz"
    with pytest.raises(KeyError):
        K.spec("M1", "ladder.f0-g1.pihalf.freq")      # <pi|hpi> admits only those two


def test_validate_ignores_legacy_and_none_and_lists_unknown():
    good, unknown = K.validate({"q": {"qubit.f_ge": 1.0, "qubit.T2": 5.0, "qubit.T1": None},
                                "": {"mm.hardware.device.qubit.f_ge": [1.0], "hw.yoko_coupler.current": 0.1},
                                "@setup": {"backend": {}}})
    assert good == {"q": {"qubit.f_ge": 1.0}} and unknown == ["q:qubit.T2"]


# ---- device: qubit factories ---------------------------------------------------------------------------------------
def test_ge_pi_is_the_calibrated_gauss(dev):
    p = dev.q.ge.pi()
    assert p == Pulse(line="qubit", freq=3563.0, gain=0.2, length=4 * 0.035, envelope=Envelope("gauss", sigma=0.035),
                      phase=0.0, name="q.ge.pi")
    assert set(p.reads) == {"q:qubit.f_ge", "q:qubit.pi_gain", "q:qubit.pi_sigma", "q:qubit.pi_shape"}


def test_hpi_phase_and_overrides(dev):
    p = dev.q.ge.hpi(phase=90)
    assert (p.phase, p.gain, p.freq) == (90, 0.1, 3563.0)
    q = dev.q.ge.pi(freq=3560.0, gain=Sweep(0, 0.5, 51))
    assert q.freq == 3560.0 and q.sweeps() == {"gain": Sweep(0, 0.5, 51)}
    assert "q:qubit.f_ge" not in q.reads and "q:qubit.pi_gain" not in q.reads and "q:qubit.pi_sigma" in q.reads
    r = dev.q.ge.pi(sigma=0.02)
    assert r.envelope.sigma == 0.02 and r.length == pytest.approx(0.08) and "q:qubit.pi_sigma" not in r.reads
    with pytest.raises(TypeError):
        dev.q.ge.pi(amp=0.3)
    with pytest.raises(TypeError):
        dev.q.ge.pi(sigma=Sweep(0.01, 0.05, 5))


def test_ef_uses_its_own_keys_and_shape(dev):
    p = dev.q.ef.pi()
    assert (p.freq, p.gain, p.length, p.envelope) == (3419.5, 0.17, 0.3, Envelope("flat_top", sigma=0.05))
    assert set(p.reads) == {"q:qubit.f_ef", "q:qubit.pi_ef_gain", "q:qubit.pi_ef_sigma", "q:qubit.pi_ef_shape",
                            "q:qubit.pi_ef_flat"}
    h = dev.q.ef.hpi(phase=-90)
    assert (h.gain, h.phase, h.length) == (0.085, -90, pytest.approx(0.14))


def test_const_pulse_has_no_sigma():
    d = Device.from_values(values(**{"qubit.pi_shape": "const", "qubit.pi_flat": 0.5}), MM_HW)
    p = d.q.ge.pi()
    assert p.envelope == CONST and p.length == 0.5 and "q:qubit.pi_sigma" not in p.reads


def test_readout_and_active_reset(dev):
    ro = dev.q.readout
    assert (ro.freq, ro.gain, ro.length, ro.trig_offset, ro.phase, ro.threshold) == (750.1, 0.05, 1.5, 1.16, 253.4, -2.16)
    p = ro.pulse()
    assert p == Pulse(line="readout", freq=750.1, gain=0.05, length=1.5, envelope=CONST, phase=253.4, name="q.readout")
    assert set(p.reads) == {"q:readout.freq", "q:readout.gain", "q:readout.length", "q:readout.phase"}
    assert "q:readout.gain" not in ro.pulse(gain=0.01).reads
    ar = dev.q.active_reset
    assert ar.pi_ge == dev.q.ge.pi() and ar.pi_ef == dev.q.ef.pi() and ar.threshold == -2.16
    assert (ar.settle, ar.margin, ar.wait) == (0.20, 0.0, 2.0)          # schema defaults (MMProgramV2 constants)
    assert "q:readout.threshold" in ar.reads and "q:qubit.pi_ef_gain" in ar.reads
    d = Device.from_values(values(**{"active_reset.settle": 0.3}), MM_HW)
    assert d.q.active_reset.settle == 0.3 and "q:active_reset.settle" in d.q.active_reset.reads


def test_missing_and_bad_values():
    v = values()
    del v["q"]["qubit.pi_gain"]
    d = Device.from_values(v, MM_HW)
    with pytest.raises(Missing, match="q:qubit.pi_gain"):
        d.q.ge.pi()
    assert d.q.ge.pi(gain=0.3).gain == 0.3               # an override needs no calibration
    with pytest.raises(ValueError, match="pi_gain"):
        Device.from_values(values(**{"qubit.pi_gain": 1.3}), MM_HW)
    with pytest.raises(KeyError):
        Device.from_values({"q": {**Q, "qubit.nonsense": 1.0}}, MM_HW, strict=True)
    assert Device.from_values({"q": {**Q, "qubit.nonsense": 1.0}}, MM_HW).unknown == ("q:qubit.nonsense",)


def test_device_is_frozen(dev):
    import dataclasses
    with pytest.raises(dataclasses.FrozenInstanceError):
        dev.wiring = None
    with pytest.raises(TypeError):
        dev.values["q"]["qubit.f_ge"] = 1.0


def test_wiring():
    w = Wiring.from_mm_hw(MM_HW)
    assert w.line("qubit").gen == 2 and w.line("manipulate_in").nqz == 2 and w.adc == 0
    assert w.line("storage_in").gen is None
    with pytest.raises(KeyError):
        w.line("cavity")
    with pytest.raises(ValueError):
        Wiring.from_mm_hw({"dacs": {"qubit_drive": {"ch": [2]}}})


# ---- device: labdev's ctx.device() form ----------------------------------------------------------------------------
def labdev_device(static: dict, doc: dict) -> dict:
    """What labdev's worker gives a job as ctx.device() (labdev/worker.py Worker.device): the static setup, with each
    value nested by the dots of its key, target "" at the top, other targets under targets_key."""
    dev = copy.deepcopy(static)
    tkey = static.get("targets_key", "targets")
    for target, kv in doc.items():
        for key, value in kv.items():
            node = dev.setdefault(tkey, {}).setdefault(target, {}) if target else dev
            *path, last = key.split(".")
            for k in path:
                node = node.setdefault(k, {})
            node[last] = value
    return dev


def test_values_of_inverts_labdev_nesting():
    v = values()
    v["M1-S4"] = {"swap.freq": 878.8, "floquet.phase_from.M1-S1": -1.8}
    v[""]["mm.hardware.device.qubit.f_ge"] = None
    static = {"backend": {"type": "sim"}, "mm_hw": MM_HW, "targets_key": "targets", "labels": {"device": "x"}}
    dev = labdev_device(static, v)
    assert values_of(dev) == v
    assert is_native(dev) and is_native(v) and not is_native({"": {}}) and not is_native({"mm": {}})


# ---- real data: bf5 flux-0.40mA through the migration -------------------------------------------------------------
def test_real_branch_pins():
    from mmlab import legacy
    fx = json.loads((DATA / "bf5-flux-0.40mA.json").read_text())
    mm = {}
    for k, v in fx["values"][""].items():
        if k.startswith("mm."):
            *p, last = k[3:].split(".")
            n = mm
            for x in p:
                n = n.setdefault(x, {})
            n[last] = v
    d = Device.from_values(legacy.values_from_mm(mm), fx["mm_hw"], strict=True)
    p = d.q.ge.pi()
    assert p.freq == 3563.0253267377566 and p.gain == 6828 / 32766 and p.envelope.sigma == 0.035
    assert p.length == pytest.approx(0.14)
    ro = d.q.readout
    assert ro.freq == 750.1 and ro.gain == 1720 / 32766 and ro.trig_offset == 500 / 430.08 and ro.length == 1.5
    assert d.q.ef.pi().gain == 5614 / 32766 and d.q.ef.hpi().gain == 2784 / 32766
    assert d.get("", "coupler.current") == 0.0004 and d.get("M1-S4", "swap.gain") == 9686 / 32766
    assert d.wiring.line("qubit").gen == 2



# ---- the manipulate mode M1 (phase 2) ------------------------------------------------------------------------------
M1 = {"freq": 4981.6, "chi_ge": -0.3175, "chi_ef": -0.2759, "kerr": -0.00354, "displace_sigma": 0.05,
      "gain_to_alpha": 40.0, "alpha_scale": 0.95, "revival_time": 1.506, "revival_time_fast": 1.738,
      "revival_stark_shift": 4.45,
      "ladder.g0-e0.pi.freq": 3563.03, "ladder.g0-e0.pi.gain": 0.21, "ladder.g0-e0.pi.sigma": 0.035,
      "ladder.g0-e0.pi.length": 0.0, "ladder.g0-e0.pi.shape": "gauss",
      "ladder.g0-e0.hpi.freq": 3563.03, "ladder.g0-e0.hpi.gain": 0.18, "ladder.g0-e0.hpi.sigma": 0.02,
      "ladder.g0-e0.hpi.length": 0.0, "ladder.g0-e0.hpi.shape": "gauss",
      "ladder.e0-f0.pi.freq": 3419.61, "ladder.e0-f0.pi.gain": 0.17, "ladder.e0-f0.pi.sigma": 0.035,
      "ladder.e0-f0.pi.shape": "gauss", "ladder.e0-f0.hpi.freq": 0, "ladder.e0-f0.hpi.gain": 0.06,
      "ladder.e0-f0.hpi.sigma": 0.035, "ladder.e0-f0.hpi.shape": "gauss",
      "ladder.f0-g1.pi.freq": 1997.32, "ladder.f0-g1.pi.gain": 0.244, "ladder.f0-g1.pi.sigma": 0.005,
      "ladder.f0-g1.pi.length": 0.537, "ladder.f0-g1.pi.shape": "flat_top",
      "ladder.g1-e1.pi.freq": 3562.73, "ladder.g1-e1.pi.gain": 0.209, "ladder.g1-e1.pi.sigma": 0.035,
      "ladder.g1-e1.pi.shape": "gauss",
      "ladder.e1-f1.pi.freq": 3419.36, "ladder.e1-f1.pi.gain": 0.1716, "ladder.e1-f1.pi.sigma": 0.035,
      "ladder.e1-f1.pi.shape": "gauss",
      "ladder.f1-g2.pi.freq": 1996.78, "ladder.f1-g2.pi.gain": 0.244, "ladder.f1-g2.pi.sigma": 0.005,
      "ladder.f1-g2.pi.length": 0.373, "ladder.f1-g2.pi.shape": "flat_top"}


@pytest.fixture
def mdev():
    return Device.from_values({**values(), "M1": dict(M1)}, MM_HW, strict=True)


def test_ladder_names():
    from mmlab.core.device import ladder_name
    assert [ladder_name(n) for n in ("g0-e0", "e3-f3", "f1-g2", "g10-e10")] == \
        [("ge", 0), ("ef", 3), ("sb", 1), ("ge", 10)]
    for bad in ("g0-e1", "f1-g1", "e0-g0", "g0e0", "x1-y2", "f0-g2"):
        with pytest.raises(ValueError):
            ladder_name(bad)
    K.check("M1", "ladder.f3-g4.pi.freq", 1997.3)
    with pytest.raises(KeyError):
        K.spec("M1", "ladder.x1-y2.pi.freq")
    with pytest.raises(ValueError):
        K.check("M1", "ladder.g0-e0.pi.freq", -1.0)


def test_rungs_are_qubit_pulses_at_their_dressed_frequency(mdev):
    p = mdev.M1.ladder("g1-e1").pi()
    assert (p.line, p.freq, p.gain, p.envelope, p.length) == ("qubit", 3562.73, 0.209, Envelope("gauss", 0.035), 0.14)
    assert p.reads == ("M1:ladder.g1-e1.pi.shape", "M1:ladder.g1-e1.pi.freq", "M1:ladder.g1-e1.pi.gain",
                       "M1:ladder.g1-e1.pi.sigma")
    assert mdev.M1.rung("ef", 1).pi().freq == 3419.36 and mdev.M1.rung("ef", 1).line == "qubit"
    h = mdev.M1.ladder("g0-e0").hpi(phase=90)
    assert (h.gain, h.envelope.sigma, h.phase, h.length) == (0.18, 0.02, 90, pytest.approx(0.08))
    assert mdev.M1.ladder("g1-e1").pi(gain=Sweep(0, 0.4, 41)).gain == Sweep(0, 0.4, 41)
    assert "M1:ladder.g1-e1.pi.gain" not in mdev.M1.ladder("g1-e1").pi(gain=0.3).reads


def test_sideband_is_a_flat_top_on_the_sideband_line(mdev):
    p = mdev.M1.sideband(0).pi()
    assert (p.line, p.freq, p.gain, p.envelope, p.length) == ("sideband", 1997.32, 0.244, Envelope("flat_top", 0.005),
                                                              0.537)
    assert mdev.M1.sideband(1).pi().length == 0.373 and mdev.M1.sideband(1).name == "f1-g2"
    assert mdev.M1.rung("sb", 1) == mdev.M1.sideband(1)


def test_uncalibrated_and_missing_rungs(mdev):
    from mmlab.core.device import NotCalibrated
    with pytest.raises(NotCalibrated):
        mdev.M1.ladder("e0-f0").hpi()
    with pytest.raises(Missing):
        mdev.M1.ladder("g2-e2").pi()
    with pytest.raises(Missing):
        mdev.M1.sideband(0).hpi()
    with pytest.raises(ValueError):
        mdev.M1.ladder("g0-e1")
    with pytest.raises(TypeError):
        mdev.M1.ladder("g0-e0").pi(ampl=0.1)


def test_displacement_takes_alpha(mdev):
    d = mdev.M1.displace(0.5, phase=90)
    assert (d.line, d.freq, d.gain, d.envelope, d.length, d.phase) == \
        ("manipulate_in", 4981.6, 0.5 / 40.0, Envelope("gauss", 0.05), pytest.approx(0.2), 90)
    assert d.reads == ("M1:freq", "M1:displace_sigma", "M1:gain_to_alpha")
    s = mdev.M1.displace(Sweep(0.0, 2.0, 21, "alpha")).gain
    assert s == Sweep(0.0, 2.0 / 40.0, 21, "alpha")
    assert mdev.M1.displace(-1.0).gain == -1.0 / 40.0
    with pytest.raises(ValueError, match="full scale"):
        mdev.M1.displace(41.0)
    assert mdev.M1.displace(1.0, gain=0.3, sigma=0.1).gain == 0.3
    assert mdev.M1.displace(1.0, sigma=0.1).gain == pytest.approx(1.0 / 40.0 * 0.05 / 0.1)   # the same area
    assert "M1:gain_to_alpha" not in mdev.M1.displace(1.0, gain=0.3).reads


def test_m1_frames_as_data(mdev):
    assert mdev.M1.freq_at(0) == 4981.6 and mdev.M1.freq_at(3) == pytest.approx(4981.6 - 3 * 0.00354)
    assert mdev.qubit_freq("ge", 1) == 3562.73                    # the calibrated rung
    assert mdev.qubit_freq("ge", 2) == pytest.approx(3563.0 + 2 * -0.3175)   # not calibrated: f_ge + n chi
    assert mdev.qubit_freq("ef", 3) == pytest.approx(3419.5 + 3 * -0.2759)
    with pytest.raises(KeyError):
        mdev.mode("S4")


def test_prep_fock(mdev):
    from mmlab.core.timeline import Delay, Play
    tl = mdev.prep_fock("M1", 2)
    plays = [o.pulse for o in tl.ops if isinstance(o, Play)]
    assert [p.name for p in plays] == ["M1.g0-e0.pi", "M1.e0-f0.pi", "M1.f0-g1.pi", "M1.g1-e1.pi", "M1.e1-f1.pi",
                                       "M1.f1-g2.pi"]
    assert [p.line for p in plays] == ["qubit", "qubit", "sideband"] * 2
    assert all(isinstance(o, Delay) and o.t == 0.01 for o in tl.ops[::3] + tl.ops[2::3])
    assert len(tl.ops) == 18 and len(mdev.prep_fock("M1", 0).ops) == 0
    assert "M1:ladder.f1-g2.pi.length" in tl.reads()


def test_parity(mdev):
    from mmlab.core.timeline import Delay, Play, Timeline
    tl = mdev.parity("M1")
    a, w, b = tl.ops
    assert isinstance(a, Play) and isinstance(w, Delay) and isinstance(b, Play)
    assert (a.pulse, w.t, b.pulse.phase) == (mdev.q.ge.hpi(), 1.506, 0.0)
    assert mdev.parity("M1", second_phase=180).ops[2].pulse == mdev.q.ge.hpi(phase=180)
    assert "M1:revival_time" in tl.reads() and "q:qubit.hpi_gain" in tl.reads()
    f = mdev.parity("M1", second_phase=180, fast=True)
    assert f.ops[0].pulse == mdev.M1.ladder("g0-e0").hpi() and f.ops[1].t == 1.738
    assert f.ops[2].pulse.phase == pytest.approx((180 + 360 * 4.45 * 1.738) % 360)
    assert {"M1:revival_time_fast", "M1:revival_stark_shift"} <= set(f.reads())
    nested = Timeline(tl, name="outer", keys=("M1:kerr",))
    assert nested.keys == ("M1:revival_time", "M1:kerr")
    assert Timeline.from_json(nested.to_json()).keys == nested.keys


def test_slow_pi(dev):
    d = Device.from_values(values(**{"qubit.slow_pi_gain": 0.00046, "qubit.slow_pi_sigma": 0.1,
                                     "qubit.slow_pi_flat": 8.06, "qubit.slow_pi_shape": "flat_top"}), MM_HW)
    p = d.q.ge.slow_pi()
    assert (p.freq, p.gain, p.envelope, p.length) == (3563.0, 0.00046, Envelope("flat_top", 0.1), 8.06)
    with pytest.raises(Missing):
        d.q.ef.slow_pi()


def test_real_branch_m1_pins():
    from mmlab import legacy
    fx = json.loads((DATA / "bf5-flux-0.40mA.json").read_text())
    mm = {}
    for k, v in fx["values"][""].items():
        if k.startswith("mm."):
            *p, last = k[3:].split(".")
            n = mm
            for x in p:
                n = n.setdefault(x, {})
            n[last] = v
    d = Device.from_values(legacy.values_from_mm(mm), fx["mm_hw"], strict=True)
    assert d.M1.ladder("e1-f1").pi().freq == 3419.3607049251427
    sb = d.M1.sideband(0).pi()
    assert (sb.freq, sb.gain, sb.length, sb.envelope.sigma) == (1997.3177966801109, 8000 / 32766, 0.5373341836363348,
                                                                0.005)
    assert d.M1.freq == 4981.602672896113 and d.M1.revival_time == 1.5060905362953152
    assert d.M1.displace(1.0).gain == pytest.approx(1 / 40.13769317310058)
    assert len([o for o in d.prep_fock("M1", 3).ops if hasattr(o, "pulse")]) == 9


# ---- storage modes and pairs (phase 3) ----------------------------------------------------------------------------------
PAIR = {"swap.freq": 878.81, "swap.gain": 0.2956, "swap.pi": 1.682, "swap.hpi": 0.841,
        "floquet.pi_frac": 40, "floquet.freq": 878.4, "floquet.gain": 0.12, "floquet.length": 0.06,
        "floquet.ramp_sigma": 0.002, "floquet.waveform": "preload_flattop", "floquet.phase_from.M1-S5": 1.35,
        "floquet.gauss_sigma": -1.0, "floquet.gauss_n_sigma": 4.0}


@pytest.fixture
def sdev():
    v = values()
    v[""]["storage.ramp_sigma"] = 0.005
    v["M1-S4"] = dict(PAIR)
    v["M1-S6"] = {**PAIR, "swap.freq": 1900.0, "swap.pi": -1.0, "floquet.waveform": "gauss", "floquet.gauss_sigma": 0.01,
                  "floquet.phase_from.M1-S4": -0.4}
    v["M1-S5"] = {**PAIR, "floquet.phase_from.M1-S4": -2.0}
    v["S4"] = {"idling_freq": -1.84, "idling_phase.S4": -154.1, "idling_phase.S5": 7.68}
    v["S5"] = {"idling_freq": -3.23, "idling_phase.S4": -1.6, "idling_phase.S5": -91.2}
    return Device.from_values(v, MM_HW, strict=True)


def test_swap_is_a_flat_top_on_the_flux_line(sdev):
    p = sdev["M1-S4"].swap.pi()
    assert p == Pulse("flux_low", 878.81, 0.2956, 1.682, Envelope("flat_top", sigma=0.005), name="M1-S4.swap.pi")
    assert p.reads == ("M1-S4:swap.freq", "M1-S4:swap.gain", "M1-S4:swap.pi", ":storage.ramp_sigma")
    h = sdev.pair(4).swap.hpi(phase=90, gain=Sweep(0.2, 0.3, 11))
    assert (h.length, h.phase, h.gain, "M1-S4:swap.gain" in h.reads) == (0.841, 90, Sweep(0.2, 0.3, 11), False)
    with pytest.raises(Missing):                                   # -1: v1's "not set"
        sdev["M1-S6"].swap.pi()
    assert sdev["M1-S6"].swap.hpi().line == "flux_high"            # 1900 MHz >= 1800 MHz
    v = dict(sdev.values)
    v["M1-S4"] = {**PAIR, "swap.ramp_sigma": 0.008}
    own = Device.from_values({t: dict(kv) for t, kv in v.items()}, MM_HW).pair("S4").swap.pi()
    assert own.envelope.sigma == 0.008 and ":storage.ramp_sigma" not in own.reads


def test_floquet_pulse(sdev):
    f = sdev["M1-S4"].floquet
    p = f.pulse()
    assert p == Pulse("flux_low", 878.4, 0.12, 0.06, Envelope("preload_flattop", sigma=0.002), name="M1-S4.floquet")
    assert f.pi_frac == 40 and f.frame == "M1-S4" and f.phase_from("S5") == 1.35
    assert f.pulse(frac=1 / 20).gain == pytest.approx(0.24)       # twice the angle: twice the gain
    with pytest.raises(ValueError, match="full scale"):
        f.pulse(frac=0.5)
    g = sdev["M1-S6"].floquet.pulse()
    assert g.envelope == Envelope("gauss", sigma=0.01) and g.length == pytest.approx(0.04)


def test_frames_as_data(sdev):
    fl = sdev.floquet_frames([4, "S5", "M1-S6"])
    assert fl["frames"] == {"M1-S4": 0.0, "M1-S5": 0.0, "M1-S6": 0.0}
    # a pulse on B shifts A by A's phase_from.B; no self term; a missing entry is 0
    assert Device.from_values({"M1-S4": {}, "M1-S7": {}}, MM_HW).floquet_frames([4, 7])["couplings"]["M1-S7"] == \
        {"M1-S4": 0.0}
    assert fl["couplings"]["M1-S5"] == {"M1-S4": 1.35, "M1-S6": 1.35}
    assert fl["couplings"]["M1-S4"] == {"M1-S5": -2.0, "M1-S6": -0.4}
    st = sdev.storage_frames([4, 5])
    assert st["frames"] == {"S4": -1.84, "S5": -3.23}
    assert st["couplings"] == {"S4": {"S4": -154.1, "S5": -1.6}, "S5": {"S4": 7.68, "S5": -91.2}}
    assert sdev["S4"].idling_phase("M1-S5") == 7.68 and sdev.storage(4).idling_freq == -1.84
    assert sdev["M1-S4"].swap.frame == "S4"


def test_prep_storage(sdev):
    v = {t: dict(kv) for t, kv in sdev.values.items()}
    v["M1"] = {"ladder.f0-g1.pi.freq": 1997.27, "ladder.f0-g1.pi.gain": 0.24, "ladder.f0-g1.pi.sigma": 0.005,
               "ladder.f0-g1.pi.length": 0.52, "ladder.f0-g1.pi.shape": "flat_top"}
    d = Device.from_values(v, MM_HW, strict=True)
    tl = d.prep_storage("S4", "1")
    plays = [o.pulse for o in tl.ops if hasattr(o, "pulse")]
    assert [p.name for p in plays] == ["q.ge.pi", "q.ef.pi", "M1.f0-g1.pi", "M1-S4.swap.pi"]
    assert [type(o).__name__ for o in tl.ops[:3]] == ["Delay", "Play", "Delay"] and tl.ops[0].t == 0.01
    x = d.prep_storage(4, "-y")
    assert x.ops[1].pulse.name == "q.ge.hpi" and x.ops[1].pulse.phase == 270.0
    assert d.prep_storage(4, "0").ops == ()
    with pytest.raises(ValueError):
        d.prep_storage(4, "2")


def test_getitem_dispatch(sdev):
    assert sdev["q"].f_ge == 3563.0 and sdev["S4"].target == "S4" and sdev["M1-S4"].storage == "S4"
    with pytest.raises(KeyError):
        sdev["M1-D2"]
