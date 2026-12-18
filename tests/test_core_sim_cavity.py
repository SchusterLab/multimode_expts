"""mmlab/core/sim.py's cavity model (qutrit x Fock) against physics worked out by hand: Fock states from the ladder,
number-selective qubit pulses, the parity revival at 1 / (2 |chi|), coherent displacements (vacuum population
exp(-|alpha|^2), parity exp(-2 |alpha|^2)), Kerr, photon loss. These are the known truths the M1 timeline tests
(tests/labdev/test_m1_sim.py) rest on. Pure: no qick."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mmlab.core.device import Device
from mmlab.core.pulse import Sweep
from mmlab.core.sim import CavityModel, CavityShots, Model, simulate
from mmlab.core.timeline import Timeline, delay, lower, measure, play

WIRING = {"dacs": {"qubit": {"ch": [2]}, "readout": {"ch": [5]}, "manipulate_in": {"ch": [3]}, "sideband": {"ch": [0]}},
          "adcs": {"readout": {"ch": [0]}}}
TRUTH = CavityModel(T1=1e6, T1_ef=1e6, T2=1e6, T2_ef=1e6, T1_m=1e9, noise=1.0)


def device(model=TRUTH, **m1):
    v = model.ideal_values()
    v["M1"].update(m1)
    return Device.from_values(v, WIRING, strict=True)


def pe(tl, model=TRUTH, reps=400, index=None, seed=0):
    """Fraction of shots read as e (the hardware rule: I above the threshold) of a timeline that ends in one read."""
    low = lower(tl, time_quantum=1 / 399.36)
    out = simulate(low, model, reps, index or {}, np.random.default_rng(seed))
    return float(np.mean(out[low.reads[-1]].real > device().q.readout.threshold))


def state_after(tl, model=TRUTH, reps=1):
    """CavityShots after the timeline (no readout in it)."""
    low = lower(tl, time_quantum=1 / 399.36)
    from mmlab.core.timeline import LDelay, LPlay
    sh = CavityShots(model, reps, np.random.default_rng(0))
    for s in low.steps:
        if isinstance(s, LPlay):
            d = sh.pulse(s.pulse, {}, low.axes)
            sh.decay(d)
            sh.t += d
        elif isinstance(s, LDelay):
            t = s.t.at({}, low.axes)
            sh.decay(t)
            sh.t += t
    return sh


def test_level_structure_is_the_documented_one():
    m = TRUTH
    E = m.energies()
    M = m.n_max + 1
    # qubit lines with n photons, mode lines, sideband lines (lab frame differences)
    for n in range(3):
        assert E[M + n] - E[n] == pytest.approx(n * m.chi_ge)
        assert E[2 * M + n] - E[M + n] == pytest.approx(n * m.chi_ef)
        assert E[n + 1] - E[n] == pytest.approx(n * m.kerr)
        lab_f = m.f_ge + m.f_ef + E[2 * M + n] - (m.f_m + E[n + 1] - E[n])
        assert m.f_sb(n) == pytest.approx(lab_f - E[n])


@pytest.mark.parametrize("n", [1, 2, 3])
def test_prep_fock_makes_n_photons_and_leaves_the_qubit_in_g(n):
    sh = state_after(device().prep_fock("M1", n))
    assert sh.photons()[0, n] > 0.97
    assert sh.populations()[0, 0] > 0.97


def test_a_spoiled_sideband_leaves_the_photon_out():
    m1 = TRUTH.ideal_values()["M1"]
    sh = state_after(device(**{"ladder.f0-g1.pi.length": m1["ladder.f0-g1.pi.length"] * 0.5}).prep_fock("M1", 1))
    assert 0.3 < sh.photons()[0, 1] < 0.7


def test_rung_pulses_are_number_selective():
    """The g1-e1 pi flips the qubit with one photon (at f_ge + chi) and barely without, through a slow pulse."""
    d = device()
    slow = d.M1.ladder("g1-e1").pi(sigma=2.0, gain=TRUTH.pi_gain(2.0))
    with_photon = state_after(Timeline(d.prep_fock("M1", 1), play(slow)))
    without = state_after(Timeline(play(slow)))
    assert with_photon.populations()[0, 1] > 0.95
    assert without.populations()[0, 1] < 0.15


def test_parity_revival_and_vacuum_parity():
    """hpi, wait 1 / (2 |chi|), hpi at 180: |0> ends in g, |1> in e."""
    d = device()
    assert d.M1.revival_time == pytest.approx(1 / (2 * 0.32))
    # n = 2: the 0.64 MHz shift during the two 0.14 us pi/2 pulses costs ~0.1
    for n, want, tol in ((0, 0.0, 0.03), (1, 1.0, 0.06), (2, 0.0, 0.12)):
        sh = state_after(Timeline(d.prep_fock("M1", n), d.parity("M1", second_phase=180)))
        assert sh.populations()[0, 1] == pytest.approx(want, abs=tol), n


@pytest.mark.parametrize("alpha", [0.3, 0.7, 1.0])
def test_displacement_is_coherent(alpha):
    """Vacuum population exp(-|alpha|^2), mean photon number |alpha|^2, parity exp(-2 |alpha|^2)."""
    d = device()
    sh = state_after(Timeline(play(d.M1.displace(alpha))))
    p = sh.photons()[0]
    assert p[0] == pytest.approx(np.exp(-alpha ** 2), abs=0.02)
    assert np.dot(np.arange(len(p)), p) == pytest.approx(alpha ** 2, rel=0.05)
    par = state_after(Timeline(play(d.M1.displace(alpha)), d.parity("M1", second_phase=180)))
    assert 1 - 2 * par.populations()[0, 1] == pytest.approx(np.exp(-2 * alpha ** 2), abs=0.04)


def test_cavity_ramsey_fringe_and_kerr():
    """D(alpha), wait t, D(alpha) at phase 360 det t: the vacuum population oscillates at det - (f_m - f_drive); the
    phase of a coherent state also runs with Kerr (larger alpha, faster)."""
    m = replace(TRUTH, kerr=0.0)
    d = device(m, freq=m.f_m - 0.2)                      # the drive 200 kHz below the mode
    det = 1.0
    ts = np.linspace(0, 3, 31)
    p0 = []
    for t in ts:
        tl = Timeline(play(d.M1.displace(0.5)), delay(t), play(d.M1.displace(0.5, phase=360 * det * t)))
        p0.append(state_after(tl, m).photons()[0, 0])
    # |alpha (1 + e^{i phi})|^2, phi = 360 det t (the frame) - 360 x 0.2 MHz x (t + 0.2 us, centre to centre)
    phi = 2 * np.pi * (det * ts - 0.2 * (ts + 0.2))
    want = np.exp(-0.25 * np.abs(1 + np.exp(1j * phi)) ** 2)
    assert np.allclose(p0, want, atol=0.03)


def test_photon_loss():
    m = replace(TRUTH, T1_m=50.0)
    sh = state_after(Timeline(device(m).prep_fock("M1", 1), delay(50.0)), m)
    assert sh.photons()[0, 1] == pytest.approx(np.exp(-1), abs=0.04)


def test_readout_projects_the_qubit_and_keeps_the_photon():
    d = device()
    tl = Timeline(d.prep_fock("M1", 1), play(d.q.ge.pi()), measure(d.q.readout))
    assert pe(tl) > 0.95
    low = lower(tl, time_quantum=1 / 399.36)
    sh = CavityShots(TRUTH, 10, np.random.default_rng(0))
    for s in low.steps:
        if hasattr(s, "pulse"):
            sh.pulse(s.pulse, {}, low.axes)
        elif hasattr(s, "readout"):
            sh.read(s.readout, {}, low.axes)
    assert np.allclose(sh.photons()[:, 1], 1.0, atol=0.05)


def test_qubit_only_timelines_agree_with_the_qutrit_model():
    """With no photons the cavity model is the qutrit: an ef Rabi point gives the same population."""
    q = Model(T1=1e6, T1_ef=1e6, T2=1e6, T2_ef=1e6, noise=1.0)
    c = CavityModel(T1=1e6, T1_ef=1e6, T2=1e6, T2_ef=1e6, noise=1.0)
    d = device(c)
    tl = Timeline(play(d.q.ge.pi()), play(d.q.ef.pi(gain=0.6 * d.q.ef.pi().gain)), play(d.q.ge.pi()),
                  measure(d.q.readout))
    assert pe(tl, q, reps=2000) == pytest.approx(pe(tl, c, reps=2000), abs=0.04)


def test_a_readout_collapses_a_superposition():
    """pi/2, read, pi/2: the second read is 50/50 (without the collapse it would be e every time)."""
    d = device()
    tl = Timeline(play(d.q.ge.hpi()), measure(d.q.readout, "a"), play(d.q.ge.hpi()), measure(d.q.readout, "b"))
    assert pe(tl, reps=2000) == pytest.approx(0.5, abs=0.05)
