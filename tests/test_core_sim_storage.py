"""mmlab/core/sim.py's storage model (qutrit x M1 x storages, flux-driven beam splitters) against physics worked out
by hand: a full and a half swap from the calibrated lengths, the gain-shifted resonance, a full swap from pi_frac
Floquet pulses, the Floquet phase matrix as the phase that keeps a Stark-amplification sequence coherent (and its
absence breaking it), storage photon loss. These are the known truths the storage timeline tests rest on
(tests/labdev/test_storage_sim.py). Pure: no qick."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mmlab.core.device import Device
from mmlab.core.sim import StorageModel, StorageShots, simulate
from mmlab.core.timeline import Timeline, delay, lower, measure, play, repeat

WIRING = {"dacs": {"qubit": {"ch": [2]}, "readout": {"ch": [5]}, "manipulate_in": {"ch": [3]}, "sideband": {"ch": [0]},
                   "flux_low": {"ch": [1]}, "flux_high": {"ch": [1]}},
          "adcs": {"readout": {"ch": [0]}}}
INF = float("inf")
TRUTH = StorageModel(T1=INF, T1_ef=INF, T2=INF, T2_ef=INF, T1_m=INF, noise=1.0)


def device(model=TRUTH, **pairs):
    v = model.ideal_storage_values()
    for t, kv in pairs.items():
        v[t.replace("_", "-")].update(kv)
    return Device.from_values(v, WIRING, strict=True)


def state(tl, model=TRUTH):
    low = lower(tl, time_quantum=1 / 399.36)
    sh = StorageShots(model, 1, np.random.default_rng(0))
    axes = low.all_axes

    def run(steps, idx):
        for s in steps:
            if hasattr(s, "pulse"):
                d = sh.pulse(s.pulse, idx, axes)
            elif hasattr(s, "steps"):
                for k in range(s.n):
                    run(s.steps, {**idx, s.axis: k})
                continue
            else:
                d = s.t.at(idx, axes)
            sh.decay(d)
            sh.t += d
    run(low.steps, {})
    return sh


def photon_in_m1(dev):
    return [play(dev.q.ge.pi()), play(dev.q.ef.pi()), play(dev.M1.sideband(0).pi())]


def test_full_and_half_swap():
    dev = device()
    sw = dev["M1-S4"].swap
    full = state(Timeline(photon_in_m1(dev), play(sw.pi())))
    assert full.photons(1)[0, 1] > 0.999 and full.photons(0)[0, 1] < 1e-3
    half = state(Timeline(photon_in_m1(dev), play(sw.hpi())))
    assert half.photons(1)[0, 1] == pytest.approx(0.5, abs=2e-3)
    two = state(Timeline(photon_in_m1(dev), play(sw.hpi()), play(sw.hpi())))
    assert two.photons(1)[0, 1] > 0.998
    s5 = state(Timeline(photon_in_m1(dev), play(dev["M1-S5"].swap.pi())))
    assert s5.photons(2)[0, 1] > 0.999 and s5.photons(1)[0, 1] < 1e-6


def test_the_resonance_moves_with_the_gain():
    """At the zero-gain resonance the drive is shift * gain^2 = 0.157 MHz off: the swap is incomplete."""
    dev = device()
    sw = dev["M1-S4"].swap
    assert sw.freq - TRUTH.f_swap[0] == pytest.approx(TRUTH.shift[0] * sw.gain ** 2)
    off = state(Timeline(photon_in_m1(dev), play(sw.pi(freq=TRUTH.f_swap[0]))))
    assert off.photons(1)[0, 1] < 0.95


def test_floquet_pulses_make_a_full_swap():
    dev = device()
    f = dev["M1-S4"].floquet
    sh = state(Timeline(photon_in_m1(dev), repeat(f.pi_frac, play(f.pulse()))))
    assert sh.photons(1)[0, 1] > 0.999
    hw = state(Timeline(photon_in_m1(dev), repeat(f.pi_frac, play(f.pulse()), hw=True)))
    assert np.allclose(hw.rho, sh.rho)


def _stark_sequence(dev, n, couplings):
    A, B = dev["M1-S4"].floquet, dev["M1-S5"].floquet
    return Timeline(photon_in_m1(dev), repeat(A.pi_frac // 2, play(A.pulse(), A.frame)),
                    repeat(n, play(B.pulse(), B.frame), play(B.pulse(phase=180), B.frame)),
                    repeat(A.pi_frac // 2, play(A.pulse(), A.frame)), **couplings)


@pytest.mark.parametrize("n", [2, 6])
def test_the_phase_matrix_keeps_the_photon_coherent(n):
    """Half a swap into S4, n pulse pairs on M1-S5, the second half: with the model's phase matrix as frame coupling
    (dev.floquet_frames) the photon ends in S4; without it the S5 pulses' Stark phase and the drive-frame walk spoil
    the second half."""
    dev = device()
    with_ = state(_stark_sequence(dev, n, dev.floquet_frames([4, 5])))
    assert with_.photons(1)[0, 1] > 0.999
    without = state(_stark_sequence(dev, n, dict(frames={"M1-S4": 0.0, "M1-S5": 0.0})))
    assert without.photons(1)[0, 1] < 0.99
    # each part of the matrix entry matters: no Stark shift (only the walk) gives another optimum
    nostark = replace(TRUTH, stark=((0.0, 0.0), (0.0, 0.0)))
    assert state(_stark_sequence(dev, n, dev.floquet_frames([4, 5])), nostark).photons(1)[0, 1] < 0.999


def test_storage_photon_loss():
    lossy = replace(TRUTH, T1_s=200.0)
    dev = device(lossy)
    sw = dev["M1-S4"].swap
    p0, p1 = (state(Timeline(photon_in_m1(dev), play(sw.pi()), delay(t)), lossy).photons(1)[0, 1] for t in (0.0, 100.0))
    assert p1 / p0 == pytest.approx(np.exp(-100.0 / 200.0), rel=1e-9)


def test_a_readout_projects_the_qubit_only():
    dev = device()
    tl = Timeline(photon_in_m1(dev), play(dev["M1-S4"].swap.pi()), play(dev.q.ge.pi()), delay(0.025),
                  measure(dev.q.readout))
    low = lower(tl, time_quantum=1 / 399.36)
    out = simulate(low, TRUTH, 200, {}, np.random.default_rng(1))
    assert np.mean(out["m"].real > dev.q.readout.threshold) > 0.99
