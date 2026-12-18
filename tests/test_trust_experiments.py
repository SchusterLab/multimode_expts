"""The trust rules reach the Experiment classes: analyze() keeps the estimator result, trusted() returns its ok and
trust_reason() its reason (experiments/trust.py). labdev's adapter mmlab.jobs.run stores ok = cls.trusted(expt) and
trust = expt.trust_reason(); the mmlab ports inherit both from these v1 classes (tests/labdev/test_mmlab_jobs.py
checks the ports). No hardware: the objects are made as from_h5file makes them (cfg and data only); the data are
synthetic, with a clean signal (trusted) and without one (not trusted).
"""
import matplotlib
import numpy as np
import pytest
from slab import AttrDict

matplotlib.use("Agg")

from experiments.single_qubit.amplitude_rabi import AmplitudeRabiExperiment  # noqa: E402
from experiments.single_qubit.length_rabi_f0g1_general import LengthRabiGeneralF0g1Experiment  # noqa: E402
from experiments.single_qubit.pulse_probe_f0g1_spectroscopy import PulseProbeF0g1SpectroscopyExperiment  # noqa: E402
from experiments.single_qubit.pulse_probe_spectroscopy import PulseProbeSpectroscopyExperiment  # noqa: E402
from experiments.single_qubit.resonator_spectroscopy import ResonatorSpectroscopyExperiment  # noqa: E402
from experiments.single_qubit.single_shot import HistogramExperiment  # noqa: E402
from experiments.single_qubit.t1 import T1Experiment  # noqa: E402
from experiments.single_qubit.t1_cavity_mode import CavityModeT1Experiment  # noqa: E402
from experiments.single_qubit.t2_cavity_displacement import CavityDisplacementRamseyExperiment  # noqa: E402
from experiments.single_qubit.t2_cavity_mode import CavityModeRamseyExperiment  # noqa: E402
from experiments.single_qubit.t2_ramsey import RamseyExperiment  # noqa: E402
from experiments.trust import TrustRule  # noqa: E402
from fitting import fitting as fitter  # noqa: E402
from theory.cavity_kerr import rigid_ramsey_p0  # noqa: E402

RNG = np.random.default_rng


def bare(cls, expt, data, device=None):
    x = cls.__new__(cls)
    x.cfg = AttrDict(dict(expt=expt, device=device or dict(readout=dict(phase=[0.0], threshold=[0.0]))))
    x.data = data
    return x


def iq(y, seed=0):
    y = np.asarray(y, float)
    q = 0.05 * RNG(seed).standard_normal(y.size)
    return dict(avgi=y, avgq=q, amps=np.abs(y + 1j * q), phases=np.angle(y + 1j * q))


def noise(n, seed=1):
    return RNG(seed).standard_normal(n)


# each case: (class, expt, data with a clean signal, data without one)
def rabi_case():
    g = np.linspace(0, 24000, 61)
    clean = -2 - 3 * np.cos(np.pi * g / 7000) + 0.1 * noise(61)
    expt = dict(pulse_type="gauss", sigma_test=0.035)
    return AmplitudeRabiExperiment, expt, dict(xpts=g, **iq(clean)), dict(xpts=g, **iq(noise(61)))


def ramsey_trace(n=201, step=0.05, f=0.53):
    t = 0.02 + step * np.arange(n)
    return t, -2 + 3 * np.cos(2 * np.pi * f * t) * np.exp(-t / 8) + 0.1 * noise(n)


def ramsey_case():
    t, y = ramsey_trace()
    expt = dict(ramsey_freq=0.5, echoes=[False, 0], checkEF=False, f0g1_cavity=0, qubits=[0])
    return RamseyExperiment, expt, dict(xpts=t, **iq(y)), dict(xpts=t, **iq(noise(t.size)))


def cavity_mode_ramsey_case():
    t = 8.0 * np.arange(376)
    y = -2 + 2 * np.cos(2 * np.pi * 0.025 * t) * np.exp(-t / 900) + 0.2 * noise(t.size)
    expt = dict(ramsey_freq=0.02, mode="storage")
    return CavityModeRamseyExperiment, expt, dict(xpts=t, **iq(y)), dict(xpts=t, **iq(noise(t.size)))


def displacement_ramsey_case():
    t = 0.05 + 0.04 * np.arange(125)
    y = -6 + 7 * rigid_ramsey_p0(t, 2.5, -1.0, 0.3) + 0.25 * noise(t.size)
    expt = dict(ramsey_freq=1.0)
    return CavityDisplacementRamseyExperiment, expt, dict(xpts=t, **iq(y)), dict(xpts=t, **iq(noise(t.size)))


def t1_case():
    t = np.linspace(0.05, 200, 41)
    y = 1.5 - 3 * (1 - np.exp(-t / 60)) + 0.05 * noise(41)
    return T1Experiment, dict(), dict(xpts=t, **iq(y)), dict(xpts=t, **iq(noise(41)))


def cavity_t1_case():
    t = np.linspace(0, 5000, 101)
    y = 2 - 7 * np.exp(-t / 800) + 0.1 * noise(101)
    expt = dict(readout="map", fock=1, mode="storage")
    return CavityModeT1Experiment, expt, dict(xpts=t, **iq(y)), dict(xpts=t, **iq(noise(101)))


def lorentz(n=201):
    f = np.linspace(3553, 3573, n)
    return f, -6 + fitter.lorfunc(f, 0, 1.5, 3563.0, 0.2) + 0.08 * noise(n)


def pulse_probe_case():
    f, y = lorentz()
    return PulseProbeSpectroscopyExperiment, dict(qubit=0, gain=60), dict(xpts=f, **iq(y)), \
        dict(xpts=f, **iq(noise(f.size)))


def f0g1_case():
    f, y = lorentz()
    return PulseProbeF0g1SpectroscopyExperiment, dict(), dict(xpts=f, **iq(y)), dict(xpts=f, **iq(noise(f.size)))


def resonator_case():
    f = np.linspace(745, 757, 101)
    amps = fitter.hangerS21func_sloped(f, 750.3, 5000.0, 1500.0, 0.6, 4.0, 6.0, -0.15) + 0.05 * noise(101)
    clean = dict(xpts=f, amps=amps, avgi=amps, avgq=0 * amps, phases=0 * amps)
    flat = 6 + 0.05 * noise(101, seed=3)
    return ResonatorSpectroscopyExperiment, dict(), clean, dict(xpts=f, amps=flat, avgi=flat, avgq=0 * flat,
                                                                phases=0 * flat)


def length_rabi_case():
    t = 0.02 + 0.025 * np.arange(61)
    clean = -2 + 3 * np.cos(np.pi * t / 0.5) + 0.1 * noise(61)        # pi length 0.5 us
    return LengthRabiGeneralF0g1Experiment, dict(), dict(xpts=t, **iq(clean)), dict(xpts=t, **iq(noise(61)))


def cavity_mode_phase_case():
    ph = 30.0 * np.arange(12)
    y = -4 + 2 * np.cos(np.radians(ph - 72)) + 0.2 * noise(12)
    expt = dict(sweep="phase", mode="manipulate", start=0.05)
    return CavityModeRamseyExperiment, expt, dict(xpts=ph, **iq(y)), dict(xpts=ph, **iq(-4 + 0.2 * noise(12)))


CASES = [rabi_case, length_rabi_case, cavity_mode_phase_case, ramsey_case, cavity_mode_ramsey_case, displacement_ramsey_case, t1_case, cavity_t1_case,
         pulse_probe_case, f0g1_case, resonator_case]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_analyze_then_trusted(case):
    cls, expt, clean, flat = case()
    assert issubclass(cls, TrustRule) and callable(getattr(cls, "trusted"))
    x = bare(cls, dict(expt), clean)
    assert not cls.trusted(x) and x.trust_reason().startswith("not analyzed")     # before analyze()
    x.analyze()
    assert cls.trusted(x) is True, x.trust_reason()       # as mmlab.jobs.run calls it: cls.trusted(expt)
    assert x.trust_reason().startswith("ok")
    y = bare(cls, dict(expt), flat)
    y.analyze()
    assert cls.trusted(y) is False and y.trust_reason() and not y.trust_reason().startswith("ok")


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_trust_numbers_in_the_data(case):
    """The estimator's numbers go into the data dict (so labdev stores them as result scalars), with <prefix>ok."""
    cls, expt, clean, _ = case()
    x = bare(cls, dict(expt), clean)
    data = x.analyze()
    oks = [k for k in (data if data is not None else x.data) if k.endswith("_ok")]
    assert len(oks) == 1 and (data if data is not None else x.data)[oks[0]] == 1.0


def test_analyze_without_fit_is_not_trusted():
    cls, expt, clean, _ = ramsey_case()
    x = bare(cls, dict(expt), clean)
    x.analyze(fit=False)
    assert not x.trusted() and x.trust_reason().startswith("not analyzed")


def test_amplitude_rabi_fit_unchanged():
    """AmplitudeRabiFitting now fits through fitting.rabi.fit_amplitude_rabi: the same fitdecaysin call, start values
    and pi-gain formula as before (the pins are the old code's numbers on this trace)."""
    cls, expt, clean, _ = rabi_case()
    x = bare(cls, dict(expt), clean)
    d = x.analyze()
    assert d["pi_gain_avgi"] == pytest.approx(7000, abs=40) and d["hpi_gain_avgi"] == pytest.approx(3500, abs=40)
    assert isinstance(d["pi_gain_avgi"], int) and np.shape(d["fit_avgi"]) == (6,) and np.shape(d["fit_err_amps"]) == (6, 6)


def test_length_rabi_pi_length_from_the_estimator():
    cls, expt, clean, _ = length_rabi_case()
    x = bare(cls, dict(expt), clean)
    x.analyze()
    res = x.trust_result                     # the named result (no LengthRabiFitting positional copy)
    assert res["pi_length"] == pytest.approx(0.5, abs=0.01) and 0 < res["pi_length_err"] < 0.01
    assert x.data["lenrabi_pi_length"] == pytest.approx(res["pi_length"])
    assert not hasattr(x, "_length_rabi_analysis") and "fit_avgi" not in x.data


def test_length_rabi_depth_uses_the_readout_levels_of_the_config():
    """The swap depth is judged against cfg.device.readout Ig / Ie: the trace (depth 6) is a full swap between levels
    7 apart, but a detuned swap between levels 14 apart (depth 0.43); with no levels in the config it is not checked."""
    cls, expt, clean, _ = length_rabi_case()
    for Ig, Ie, ok in ((-6.0, 1.0, True), (-12.0, 2.0, False)):
        x = bare(cls, dict(expt), dict(clean), device=dict(readout=dict(phase=[0.0], threshold=[0.0], Ig=[Ig], Ie=[Ie])))
        x.analyze()
        assert x.trust_result["ok"] is ok and x.data["lenrabi_depth"] == pytest.approx(6 / (Ie - Ig), abs=0.02)
    x = bare(cls, dict(expt), dict(clean))
    x.analyze()
    assert x.trust_result["ok"] and np.isnan(x.trust_result["depth"])


def test_t1_named_results_and_curve():
    """T1Experiment keeps every channel's result by name (no positional fit_avgi); the data dict has the I-channel
    numbers as t1_<name>, and contract.curve draws the fit."""
    from fitting.contract import curve
    cls, expt, clean, _ = t1_case()
    x = bare(cls, dict(expt), clean)
    d = x.analyze()
    assert "fit_avgi" not in d and d["t1_T1"] == pytest.approx(60, rel=0.1)
    assert d["t1_T1_err"] == pytest.approx(x.trust_result["T1_err"]) and set(x.estimates) == {"amps", "avgi", "avgq"}
    t = d["xpts"][:-1]
    assert np.allclose(curve(x.trust_result, t), 1.5 - 3 + 3 * np.exp(-t / 60), atol=0.1)


def test_histogram_trust():
    rng = RNG(5)
    n = 3000
    g = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    e = 8 + rng.standard_normal(n) + 1j * rng.standard_normal(n)
    e[: n // 30] -= 8          # 3 % pi-pulse error
    expt = dict(active_reset=False, check_e=True, check_f=False, qubits=[0])
    x = bare(HistogramExperiment, expt, dict(Ig=g.real, Qg=g.imag, Ie=e.real, Qe=e.imag))
    x.analyze(verbose=False)
    assert x.trusted(), x.trust_reason()
    assert x.data["ss_ok"] == 1.0 and x.data["ss_fidelity"] == pytest.approx(0.97, abs=0.015)
    bad = 0.6 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    y = bare(HistogramExperiment, expt, dict(Ig=g.real, Qg=g.imag, Ie=bad.real + 0.5, Qe=bad.imag))
    y.analyze(verbose=False)
    assert not y.trusted() and "not separated" in y.trust_reason()
