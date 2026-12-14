"""mmlab readout_efficiency: the three programs build on the pinned config, the dephasing and SNR experiments acquire
on MockQickSocV2 in the shapes the estimators read, and the estimators recover known synthetic values."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fitting import readout_efficiency as F  # noqa: E402
from mmlab import config  # noqa: E402
from mmlab.experiments.single_qubit import readout_efficiency as R  # noqa: E402
from tests.labdev.test_port_single_qubit_rest import make, pulses_on, par, G  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def test_dephasing_program_and_shapes(cfg):
    x = make(R.MeasDephasingExperiment, cfg, gain_start=0, gain_stop=800, gain_expts=5,
             phase_expts=6, ring_us=3.0)
    d = x.acquire()
    assert d["avgi"].shape == (5, 6) and d["gains"][-1] == 800
    p = x.prog
    res = p.res_ch
    assert pulses_on(p, res) == ["meas_tone", "readout"]
    g = par(p, "meas_tone", "gain")
    assert g.min() == pytest.approx(0) and g.max() == pytest.approx(800 * G, rel=1e-3)
    assert par(p, "meas_tone", "length") == pytest.approx(float(cfg.device.readout.readout_length[0]), abs=0.01)
    ph = par(p, "hpi_2", "phase")
    assert ph.min() == pytest.approx(0) and ph.max() == pytest.approx(300, abs=0.1)


def test_snr_shapes(cfg):
    x = make(R.ReadoutSNRExperiment, cfg, gains=[400, 800], gate_based=False)
    d = x.acquire()
    assert d["Ig"].shape == (2, 10) and d["Qe"].shape == (2, 10)
    assert x.cfg.device.readout.gain == [800.0]


def test_trace_program_builds(cfg):
    x = make(R.ReadoutTraceExperiment, cfg, trace_us=4.0, trace_trig_us=0.0,
             pulse_e=True)
    p = R.ReadoutTraceProgram(soccfg=x.soccfg, cfg=x.cfg)
    assert "pi_qubit_ge" in pulses_on(p, p._ch(p.qubit_chs))


def test_estimators_recover_synthetic():
    rng = np.random.default_rng(0)
    g, th = np.linspace(0, 800, 13), np.arange(12) * 30.0
    C, phi = np.exp(-2e-6 * g ** 2), 3e-6 * g ** 2
    xx = 0.5 - 0.5 * C[:, None] * np.cos(np.deg2rad(th)[None, :] + phi[:, None])
    z = (1 + 2j) + (3 - 1j) * xx + 0.005 * (rng.normal(size=xx.shape) + 1j * rng.normal(size=xx.shape))
    r = F.fit_dephasing(dict(gains=g, phases_deg=th, avgi=z.real, avgq=z.imag))
    assert r["beta_per_gain2"] == pytest.approx(2e-6, rel=0.02)
    assert r["stark_phase_per_gain2"] == pytest.approx(3e-6, rel=0.02)
    gains, n = np.array([400.0, 1000, 1720]), 4000
    d = dict(gains=gains, Ig=[], Qg=[], Ie=[], Qe=[])
    for gg in gains:
        sep, u = 0.003 * gg, np.exp(0.7j)
        zg = (np.where(rng.random(n) < 0.02, sep, 0) + rng.normal(size=n) + 1j * rng.normal(size=n)) * u
        ze = (np.where(rng.random(n) < 0.05, 0, sep) + rng.normal(size=n) + 1j * rng.normal(size=n)) * u
        for k, v in (("Ig", zg.real), ("Qg", zg.imag), ("Ie", ze.real), ("Qe", ze.imag)):
            d[k].append(v)
    s = F.fit_snr(d)
    assert s["snr_per_gain"] == pytest.approx(0.003, rel=0.03)
    e = F.efficiency(s["snr_per_gain"], s["snr_per_gain_err"], r["beta_per_gain2"], r["beta_per_gain2_err"], 8e9)
    assert e["eta_box"] == pytest.approx(0.003 ** 2 / (8 * 2e-6), rel=0.08)


def test_linearity_program_builds(cfg):
    x = make(R.ReadoutLinearityExperiment, cfg, gains=[200, 1720], freqs=[744.0, 750.1], trace_us=5.0,
             trace_trig_us=0.0)
    c = x.cfg.copy()
    from slab import AttrDict
    c = AttrDict(c)
    c.device.readout.gain, c.device.readout.frequency = [200.0], [744.0]
    c.expt = AttrDict(dict(c.expt, pulse_e=False))
    p = R.ReadoutTraceProgram(soccfg=x.soccfg, cfg=c)
    assert par(p, "readout", "gain") == pytest.approx(200 * G, rel=1e-3)
    assert par(p, "readout", "freq") == pytest.approx(744.0, abs=0.01)


def test_reflection_fit_recovers_synthetic():
    rng = np.random.default_rng(3)
    f = np.linspace(748.9, 750.9, 41)
    p = [1.5, 0.0, 1.0, 0.21, 0.95, -0.2, 0.69, 750.03]
    z = F.reflection(p, f, 1, float(np.mean(f))) + 0.02 * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
    r = F.fit_reflection(f, z)
    assert r["kappa_MHz"] == pytest.approx(0.69, rel=0.05)
    assert r["f0"] == pytest.approx(750.03, abs=0.01)
    assert r["kext_over_k"] == pytest.approx(0.95, rel=0.05)


def test_dephasing_and_snr_set_the_trust_rule(cfg):
    """MeasDephasing / ReadoutSNR have their own analyze(): it sets trust_result from fitting.readout_efficiency's
    assess_dephasing / assess_snr, so mmlab.jobs.run stores ok = cls.trusted(expt) and the reason."""
    from experiments.trust import TrustRule
    rng = np.random.default_rng(1)
    g, th = np.linspace(0, 48, 13), np.arange(12) * 30.0
    C = np.exp(-1e-3 * g ** 2)
    xx = 0.5 - 0.5 * C[:, None] * np.cos(np.deg2rad(th)[None, :])
    z = (1 + 2j) + (3 - 1j) * xx + 0.01 * (rng.normal(size=xx.shape) + 1j * rng.normal(size=xx.shape))
    x = make(R.MeasDephasingExperiment, cfg, gain_start=0, gain_stop=48, gain_expts=13, phase_expts=12, ring_us=3.0)
    assert isinstance(x, TrustRule) and not x.trusted()
    x.data = dict(gains=g, phases_deg=th, avgi=z.real, avgq=z.imag)
    x.analyze()
    assert x.trusted() and x.trust_reason().startswith("ok"), x.trust_reason()
    x.data = dict(gains=g * 20, phases_deg=th, avgi=z.real, avgq=z.imag)    # same data, said to be 0..960
    x.data["avgi"][1:] = x.data["avgi"][-1]                                  # gone after the first gain
    x.data["avgq"][1:] = x.data["avgq"][-1]
    x.analyze()
    assert not x.trusted() and "decay not resolved" in x.trust_reason()

    gains = [50.0, 100.0, 200.0, 300.0]
    sh = {k: [] for k in ("Ig", "Qg", "Ie", "Qe")}
    for gg in gains:
        for st, mu in (("g", 0.0), ("e", 0.015 * gg)):
            zz = mu + rng.normal(size=2000) + 1j * rng.normal(size=2000)
            sh[f"I{st}"].append(zz.real)
            sh[f"Q{st}"].append(zz.imag)
    y = make(R.ReadoutSNRExperiment, cfg, gains=gains, gate_based=False)
    y.data = dict(gains=np.asarray(gains), **{k: np.asarray(v) for k, v in sh.items()})
    y.analyze()
    assert y.trusted() and y.trust_reason().startswith("ok"), y.trust_reason()
