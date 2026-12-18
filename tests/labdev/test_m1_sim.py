"""The M1 timelines through the whole path with known truth: timeline -> compile (qick 0.2.450) -> the core's mock
board answered by mmlab.core.sim's CavityModel (qutrit x Fock: chi, Kerr, sideband, displacement) -> acquisition ->
the estimator. The calibration starts from the model's ideal values (CavityModel.ideal_values) with the value under
test spoiled; the estimator must find the model's number, and must refuse a scan with no signal. One test runs the
labdev job entry (mmlab.m1.run) on a fake ctx with backend sim.

`uv run tools/test_labdev.py tests/labdev/test_m1_sim.py`
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from mmlab import m1 as E
from mmlab.core.device import Device
from mmlab.core.mock import MockQickSocV2, snapshot_soccfg
from mmlab.core.pulse import Sweep
from mmlab.core.run import acquire, analyze
from mmlab.core.sim import CavityModel, Responder
from tests.labdev.test_sequencer_sim import WIRING, FakeCtx

SOCCFG = snapshot_soccfg()
TRUTH = CavityModel(T1=300.0, T1_ef=150.0, T2=200.0, T2_ef=60.0, T1_m=1000.0, noise=20.0, n_max=4)


def device(model=TRUTH, q=None, **m1):
    v = model.ideal_values()
    v["q"].update(q or {})
    v["M1"].update(m1)
    return Device.from_values(v, WIRING, strict=True)


def go(scan, model=TRUTH, seed=1):
    soc = MockQickSocV2(SOCCFG, respond=Responder(model, seed=seed))
    data = acquire(scan, soc, SOCCFG, WIRING)
    return data, analyze(scan, data)


def ideal(key):
    return TRUTH.ideal_values()["M1"][key]


# ---- the ladder -------------------------------------------------------------------------------------------------------
def test_rung_ramsey_finds_the_dressed_qubit_frequency():
    """g1-e1 stored 120 kHz high: delta = f_true - f_pulse = -0.12 MHz."""
    dev = device(**{"ladder.g1-e1.pi.freq": TRUTH.f_ge_n(1) + 0.12})
    _, r = go(E.rung_ramsey(dev, "g1-e1", Sweep(0.01, 6.01, 121), detuning=0.5, reps=200))
    assert r["ok"], r["reason"]
    assert r["delta"] == pytest.approx(-0.12, abs=0.01)


def test_rung_amplitude_rabi_finds_the_e1_f1_pi_gain():
    _, r = go(E.rung_amplitude_rabi(device(), "e1-f1", Sweep(0.0, 0.5, 51), reps=200))
    assert r["ok"], r["reason"]
    assert r["pi_gain"] == pytest.approx(ideal("ladder.e1-f1.pi.gain"), rel=0.03)


def test_error_amplification_of_a_rung_gain():
    true = ideal("ladder.g1-e1.pi.gain")
    dev = device(**{"ladder.g1-e1.pi.gain": 1.04 * true})
    _, r = go(E.error_amplification(dev, "g1-e1", Sweep(0.94 * true, 1.06 * true, 21), n_max=4, reps=150))
    assert r["ok"], r["reason"]
    assert r["best"] == pytest.approx(true, rel=0.01)


def test_sideband_spectroscopy_finds_f0_g1():
    dev = device()
    f0 = TRUTH.f_sb(0)
    _, r = go(E.sideband_spectroscopy(dev, 0, Sweep(f0 - 1.5, f0 + 1.5, 61), gain=0.02, length=3.0, reps=200))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(f0, abs=0.03)


def test_sideband_spectroscopy_without_a_sideband_is_refused():
    dead = replace(TRUTH, rabi_sb=1e-6)
    f0 = TRUTH.f_sb(0)
    _, r = go(E.sideband_spectroscopy(device(dead), 0, Sweep(f0 - 1.5, f0 + 1.5, 61), gain=0.02, length=3.0,
                                      reps=100), model=dead)
    assert not r["ok"] and r["reason"]


def test_sideband_length_rabi_finds_the_f1_g2_pi_length():
    """The second sideband: rate x sqrt(2), so its pi plateau is shorter (the model's own number)."""
    _, r = go(E.sideband_length_rabi(device(), 1, Sweep(0.0075, 0.8, 64), reps=200))
    assert r["ok"], r["reason"]
    assert r["pi_length"] == pytest.approx(ideal("ladder.f1-g2.pi.length"), abs=0.02)


def test_chevron_centre():
    f0 = TRUTH.f_sb(0)
    dev = device(**{"ladder.f0-g1.pi.freq": f0 - 0.3})
    _, r = go(E.sideband_chevron(dev, 0, Sweep(f0 - 1.5, f0 + 1.5, 13), Sweep(0.0075, 3.0, 49), reps=400))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(f0, abs=0.05)


def test_n1_map_finds_the_single_pulse_optimum():
    f0 = TRUTH.f_sb(0)
    L = ideal("ladder.f0-g1.pi.length")
    dev = device(**{"ladder.f0-g1.pi.freq": f0 + 0.1})
    _, r = go(E.n1_map(dev, 0, Sweep(f0 - 0.5, f0 + 0.7, 31), Sweep(0.85 * L, 1.15 * L, 5), reps=150))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(f0, abs=0.02)


# ---- M1 itself --------------------------------------------------------------------------------------------------------
def _true_revival(model):
    """The wait that maps |1> best onto g with the device's pulses, from the noiseless model (the pi/2 pulses take
    time, so it is shorter than 1 / (2 |chi|))."""
    import numpy as np

    from mmlab.core.sim import CavityShots
    from mmlab.core.timeline import LPlay, Timeline, delay, lower, play
    dev = device(model)
    q = dev.q
    best = None
    for w in np.linspace(1.2, 1.7, 251):
        tl = Timeline(dev.prep_fock("M1", 1), play(q.ge.hpi()), delay(float(w)), play(q.ge.hpi()))
        low = lower(tl)
        sh = CavityShots(replace(model, T1=1e9, T1_ef=1e9, T2=1e9, T2_ef=1e9, T1_m=1e12), 1, np.random.default_rng(0))
        for s in low.steps:
            d = sh.pulse(s.pulse, {}, low.axes) if isinstance(s, LPlay) else s.t.at({}, low.axes)
            sh.decay(d)
            sh.t += d
        pg = sh.populations()[0, 0]
        if best is None or pg > best[1]:
            best = (float(w), pg)
    return best[0]


def test_parity_delay_finds_the_revival():
    truth = _true_revival(TRUTH)
    assert truth == pytest.approx(TRUTH.revival_time() - 0.165, abs=0.03)
    _, r = go(E.parity_delay(device(), Sweep(0.01, 3.0, 100), reps=200))
    assert r["ok"], r["reason"]
    assert r["revival_time"] == pytest.approx(truth, abs=0.03)


def test_parity_frequency_finds_m1():
    dev = device()
    _, r = go(E.parity_frequency(dev, Sweep(TRUTH.f_m - 4, TRUTH.f_m + 4, 81), alpha=1.0, sigma=0.3, reps=600))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(TRUTH.f_m, abs=0.05)


def test_cavity_ramsey_finds_the_mode_frequency():
    """M1 stored 150 kHz low: delta = f_m - f_drive = +0.15 MHz."""
    m = replace(TRUTH, kerr=0.0)
    dev = device(m, freq=m.f_m - 0.15)
    _, r = go(E.cavity_ramsey(dev, Sweep(0.01, 4.01, 101), detuning=1.0, alpha=0.6, reps=300), model=m)
    assert r["ok"], r["reason"]
    assert r["delta"] == pytest.approx(0.15, abs=0.01)


def test_cavity_kerr_finds_the_kerr():
    m = replace(TRUTH, kerr=-0.05, T1_m=1e5, n_max=6)
    dev = device(m)
    _, r = go(E.cavity_kerr(dev, Sweep(0.01, 3.01, 61), Sweep(0.4, 1.2, 5), detuning=1.0, reps=200), model=m)
    assert r["ok"], r.get("reason")
    assert r["kerr"] == pytest.approx(-0.05, abs=0.006)


def test_parity_gain_finds_gain_to_alpha():
    """gain_to_alpha stored 10 % high: the vacuum-parity width gives the model's value."""
    true = TRUTH.gain_to_alpha(0.05)
    dev = device(gain_to_alpha=1.1 * true)
    _, r = go(E.parity_gain(dev, Sweep(0.0, 1.3, 27), reps=600))
    assert r["ok"], r["reason"]
    assert r["gain_to_alpha"] == pytest.approx(true, rel=0.03)
    assert r["alpha_scale"] == pytest.approx(1.0, abs=0.08)
    assert 0.8 < r["kept"] <= 1.0


def test_parity_gain_without_a_displacement_is_refused():
    dead = replace(TRUTH, disp_rate=1e-3)
    _, r = go(E.parity_gain(device(), Sweep(0.0, 1.3, 27), reset=False, reps=100), model=dead)
    assert not r["ok"] and r["reason"]


def test_m1_t1():
    m = replace(TRUTH, T1_m=150.0)
    _, r = go(E.m1_t1(device(m), Sweep(0.0, 450.0, 31), reps=200), model=m)
    assert r["ok"], r["reason"]
    assert r["T1"] == pytest.approx(150.0, rel=0.2)


# ---- the job entry ----------------------------------------------------------------------------------------------------
def _nest(kv):
    out: dict = {}
    for k, v in kv.items():
        node = out
        *path, last = k.split(".")
        for x in path:
            node = node.setdefault(x, {})
        node[last] = v
    return out


def test_job_entry_on_a_sim_setup():
    v = TRUTH.ideal_values()
    dev = dict(backend={"type": "sim"}, mm_hw=WIRING, targets_key="targets",
               targets={t: _nest(kv) for t, kv in v.items()})
    ctx = FakeCtx(json.loads(json.dumps(dev)))
    res = E.run(ctx, "parity_delay", wait="0.01:3.0:40", reps="50", avoid_yoko=True, sim=Responder(TRUTH))
    assert res["run"] == 7 and len(ctx.saved) == 1
    s = ctx.saved[0]
    assert s["name"] == "parity_delay" and s["cfg"]["experiment"] == "m1.parity_delay"
    assert "M1:ladder.f0-g1.pi.length" in s["cfg"]["reads"] and "q:qubit.hpi_gain" in s["cfg"]["reads"]
    assert s["data"]["m_I"].shape == (40,)
    json.dumps(s["cfg"])
    with pytest.raises(KeyError, match="no M1 experiment"):
        E.run(ctx, "nope", avoid_yoko=True)
