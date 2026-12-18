"""The storage timelines through the whole path with known truth: timeline -> compile (qick 0.2.450) -> the core's
mock board answered by mmlab.core.sim's StorageModel (qutrit x M1 x storages; beam splitters with a gain-shifted
resonance and Stark phases) -> acquisition -> the estimator. The calibration starts from the model's ideal values
(StorageModel.ideal_storage_values) with the value under test spoiled; the estimator must find the model's number and
must refuse a scan with no signal. One test runs the labdev job entry (mmlab.storage.run) on a fake ctx.

`uv run tools/test_labdev.py tests/labdev/test_storage_sim.py`
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from mmlab import storage as S
from mmlab.core.device import Device
from mmlab.core.mock import MockQickSocV2, snapshot_soccfg
from mmlab.core.pulse import Sweep
from mmlab.core.run import acquire, analyze
from mmlab.core.sim import Responder, StorageModel
from tests.labdev.test_m1_sim import _nest
from tests.labdev.test_sequencer_sim import WIRING, FakeCtx

SOCCFG = snapshot_soccfg()
INF = float("inf")
ONE = StorageModel(stors=(4,), f_swap=(868.65,), bs_rate=(2.2,), shift=(2.0,), stark=((0.0,),), n_max=1,
                   T1=300.0, T1_ef=150.0, T2=INF, T2_ef=INF, T1_m=INF, noise=20.0)
TWO = StorageModel(n_max=1, T1=INF, T1_ef=INF, T2=INF, T2_ef=INF, T1_m=INF, noise=20.0)


def device(model=ONE, **rows):
    v = model.ideal_storage_values(pi_frac=4)
    for t, kv in rows.items():
        v[t].update(kv)
    return Device.from_values(v, WIRING, strict=True)


def go(scan, model=ONE, seed=1):
    soc = MockQickSocV2(SOCCFG, respond=Responder(model, seed=seed))
    data = acquire(scan, soc, SOCCFG, WIRING)
    return data, analyze(scan, data)


def ideal(key, model=ONE, row="M1-S4"):
    return model.ideal_storage_values(pi_frac=4)[row][key]


def test_storage_spectroscopy_finds_the_weak_line():
    g = 1000 / 32766
    f0 = ONE.swap_freq(4, g)
    _, r = go(S.storage_spectroscopy(device(), 4, Sweep(f0 - 0.6, f0 + 0.6, 61), gain=g, length=5.0, reps=150, relax=1.0))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(f0, abs=0.01)


def test_storage_spectroscopy_without_a_swap_is_refused():
    dead = replace(ONE, bs_rate=(1e-6,))
    f0 = ONE.swap_freq(4, 0.03)
    _, r = go(S.storage_spectroscopy(device(dead), 4, Sweep(f0 - 0.6, f0 + 0.6, 61), reps=100, relax=1.0), model=dead)
    assert not r["ok"]


def test_chevron_finds_the_swap_resonance_at_the_working_gain():
    """The stored frequency is 0.25 MHz off: the chevron's centre is the gain-shifted resonance."""
    true = ideal("swap.freq")
    dev = device(**{"M1-S4": {"swap.freq": true + 0.25}})
    F = Sweep(true + 0.25 - 0.6, true + 0.25 + 0.6, 11)
    _, r = go(S.storage_chevron(dev, 4, F, Sweep(0.02, 2.97, 60), reps=80, relax=1.0))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(true, abs=0.015)
    assert r["pi_length"] == pytest.approx(ONE.swap_area(4, ideal("swap.gain")), rel=0.03)    # pi / Omega: the area


def test_chevron_without_a_swap_is_refused():
    dead = replace(ONE, bs_rate=(1e-6,))
    true = ideal("swap.freq")
    _, r = go(S.storage_chevron(device(dead), 4, Sweep(true - 0.6, true + 0.6, 11), Sweep(0.02, 2.97, 60), reps=60,
                                relax=1.0), model=dead)
    assert not r["ok"]


def test_storage_length_rabi_finds_the_pi_length():
    _, r = go(S.storage_length_rabi(device(), 4, Sweep(0.02, 3.0, 76), reps=150, relax=1.0))
    assert r["ok"], r["reason"]
    assert r["pi_length"] == pytest.approx(ideal("swap.pi"), rel=0.03)


@pytest.mark.parametrize("par", ["frequency", "gain"])
def test_storage_error_amplification(par):
    """frequency 25 kHz high, or gain 4 % high: the product peak is at the model's value."""
    key = "swap.freq" if par == "frequency" else "swap.gain"
    true = ideal(key)
    if par == "frequency":
        dev, x = device(**{"M1-S4": {key: true + 0.025}}), Sweep(true + 0.025 - 0.1, true + 0.025 + 0.1, 41)
    else:
        dev, x = device(**{"M1-S4": {key: 1.04 * true}}), Sweep(0.94 * true, 1.10 * true, 33)
    _, r = go(S.storage_error_amplification(dev, 4, x, parameter=par, n_max=8, reps=120, relax=1.0))
    assert r["ok"], r["reason"]
    if par == "frequency":
        assert r["best"] == pytest.approx(true, abs=0.004)
    else:
        assert r["best"] == pytest.approx(true, rel=0.01)


@pytest.mark.parametrize("par", ["frequency", "gain"])
def test_floquet_error_amplification(par):
    """The pi/4 Floquet pulse, frequency 15 kHz high or gain 5 % high."""
    key = "floquet.freq" if par == "frequency" else "floquet.gain"
    true = ideal(key)
    if par == "frequency":
        dev, x = device(**{"M1-S4": {key: true + 0.015}}), Sweep(true + 0.015 - 0.08, true + 0.015 + 0.08, 33)
    else:
        dev, x = device(**{"M1-S4": {key: 1.05 * true}}), Sweep(0.9 * true, 1.14 * true, 25)
    _, r = go(S.floquet_error_amplification(dev, 4, x, parameter=par, n_max=4, reset=False, reps=120, relax=1.0))
    assert r["ok"], r["reason"]
    if par == "frequency":
        assert r["best"] == pytest.approx(true, abs=0.004)
    else:
        assert r["best"] == pytest.approx(true, rel=0.015)


def test_stark_amplification_finds_the_phase_matrix_entry():
    """M1-S4:floquet.phase_from.M1-S5 of the model (Stark phase of an S5 pulse on S4 minus the walk of S4's drive
    frame): the scan of the frame coupling S5 -> S4 peaks there."""
    true = ideal("floquet.phase_from.M1-S5", TWO)
    dev = device(TWO)
    _, r = go(S.stark_amplification(dev, 4, 5, Sweep(true - 8, true + 8, 41), n_pulses=(0, 2, 4, 6), reset=False,
                                    reps=150, relax=1.0), model=TWO)
    assert r["ok"], r["reason"]
    assert r["phase_from"] == pytest.approx(true, abs=0.4)


def test_storage_t1():
    lossy = replace(ONE, T1_s=150.0, T1=INF, T1_ef=INF)
    _, r = go(S.storage_t1(device(lossy), 4, Sweep(0.0, 450.0, 31), reps=150, relax=1.0), model=lossy)
    assert r["ok"], r["reason"]
    assert r["T1"] == pytest.approx(150.0, rel=0.12)


def test_job_entry_on_a_sim_setup():
    v = ONE.ideal_storage_values(pi_frac=4)
    setup = v.pop("")
    dev = dict(backend={"type": "sim"}, mm_hw=WIRING, targets_key="targets",
               targets={t: _nest(kv) for t, kv in v.items()}, storage={"ramp_sigma": setup["storage.ramp_sigma"]},
               manipulate={"ramp_sigma": setup["manipulate.ramp_sigma"]})
    ctx = FakeCtx(json.loads(json.dumps(dev)))
    over = json.dumps({"M1-S4": {"swap.gain": 0.25}})
    res = S.run(ctx, "storage_length_rabi", stor="4", length="0.02:3.0:30", reps="40", relax="1.0", avoid_yoko=True,
                device_overrides=over, sim=Responder(ONE))
    assert res["run"] == 7 and len(ctx.saved) == 1
    s = ctx.saved[0]
    assert s["cfg"]["experiment"] == "storage.storage_length_rabi" and s["cfg"]["device_overrides"] == json.loads(over)
    assert "M1-S4:swap.freq" in s["cfg"]["reads"] and ":storage.ramp_sigma" in s["cfg"]["reads"]
    assert "M1-S4:swap.gain" in s["cfg"]["reads"] and s["data"]["m_I"].shape == (30,)
    flux = [o for o in s["cfg"]["timeline"]["ops"] if o.get("op") == "play" and o["pulse"]["line"] == "flux_low"]
    assert flux[0]["pulse"]["gain"] == 0.25                 # the override, not the configuration
    with pytest.raises(KeyError, match="no storage experiment"):
        S.run(ctx, "nope", avoid_yoko=True)
