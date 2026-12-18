"""analyze() and display() of the Experiments that fit a cavity Kerr from displacement cavity Ramsey traces
(experiments/cavity_kerr_analysis.py): each builds its traces from its own data layout and calls
fitting.cavity_kerr.assess_kerr_ramsey. No hardware: the objects are made as from_h5file makes them (cfg and data only).

Real data: the main-drive traces of tests/data/cavity_kerr/cavity_ramsey_runs.json (the sign-check traces are at
another drive frequency, which a gain sweep does not have). Synthetic data: theory/cavity_kerr via ramsey_trace_model.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from slab import AttrDict

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.qsim.cavity_ramsey_flux_excursion import CavityFluxExcursionRamseyExperiment  # noqa: E402
from experiments.qsim.floquet_displacement_kerr import FloquetDisplacementKerrExperiment  # noqa: E402
from experiments.qsim.kerr import KerrCavityRamseyExperiment  # noqa: E402
from experiments.single_qubit.t2_cavity import CavityRamseyGainSweepExperiment  # noqa: E402
from experiments.single_qubit.t2_cavity_displacement import CavityDisplacementGainSweepExperiment  # noqa: E402
from fitting.cavity_kerr import ramsey_trace_model  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "cavity_kerr" / "cavity_ramsey_runs.json"
# assess_kerr_ramsey with its defaults on the main-drive traces of each set (K kHz, K_err kHz)
PIN = {"0.15mA": (-50.70, 0.48), "0.40mA": (-3.69, 0.38)}
G2A = 0.0013423
GAINS = np.array([224, 373, 522, 671, 820, 969], float)
E_TRUTH = dict(chi_khz=-180.0, chi_prime_khz=-12.0, phi0=1.1, tau_us=40.0)


def fixture_sweep(name):
    """-> (t_us, gains, ys (gain x t), drive_mhz, rf_mhz, gain_to_alpha) of the main-drive traces of a set."""
    s = json.loads(FIXTURE.read_text())["sets"][name]
    fds = [x["drive_mhz"] for x in s["traces"]]
    drive = max(set(fds), key=fds.count)
    main = [x for x in s["traces"] if x["drive_mhz"] == drive]
    return (np.array(main[0]["t_us"]), np.array([x["gain"] for x in main]), np.array([x["y"] for x in main]),
            drive, s["rf_mhz"], s["gain_to_alpha"])


def synthetic_rows(t, gains, *, kerr_khz, rf, seed, detuning_khz=1.0, phi0=0.3, tau_us=150.0, noise=0.2, e=None):
    """-> (ys_g, ys_e): gain x t readout signals; ys_e (qubit in e, contrast of the other sign) is None without e."""
    rng = np.random.default_rng(seed)

    def rows(D, K, ph, tau, sgn):
        out = []
        for g in gains:
            M = ramsey_trace_model(t, (g * G2A) ** 2, D - rf, K, ph, 1 / tau)
            out.append(rng.uniform(-5, -3) + sgn * rng.uniform(5, 7) * M + noise * rng.standard_normal(t.size))
        return np.array(out)

    D, K = detuning_khz / 1e3, kerr_khz / 1e3
    ys_g = rows(D, K, phi0, tau_us, 1)
    ys_e = None if e is None else rows(D + e["chi_khz"] / 1e3, K + e["chi_prime_khz"] / 1e3, e["phi0"],
                                       e["tau_us"], -1)
    return ys_g, ys_e


def bare(cls, cfg, data):
    """An Experiment object as from_h5file makes it: cfg and data, no hardware."""
    x = cls.__new__(cls)
    x.cfg, x.data, x.fname = AttrDict(cfg), data, "test.h5"
    return x


def assert_h5_safe(data):
    for k, v in data.items():
        assert np.asarray(v).dtype.kind not in "USO", k


def test_cavity_ramsey_gain_sweep_on_device_data():
    """t2_cavity.CavityRamseyGainSweepExperiment: g_avgi rows, xpts per gain, drive at user_defined_pulse[1],
    gain_to_alpha from cfg.expt (it overrides the device value, as the notebooks pass it)."""
    t, gains, ys, drive, rf, g2a = fixture_sweep("0.15mA")
    data = dict(gain_list=gains, xpts=np.tile(t, (gains.size, 1)), g_avgi=ys, e_avgi=np.zeros_like(ys))
    cfg = dict(expt=dict(ramsey_freq=rf, user_defined_pulse=[True, drive, 0, 0.05, 0, 4], gain_to_alpha=g2a,
                         do_g_and_e=False),
               device=dict(manipulate=dict(gain_to_alpha=[1.0])))
    x = bare(CavityRamseyGainSweepExperiment, cfg, data)
    out = x.analyze()
    k, k_err = PIN["0.15mA"]
    assert out is data and out["kerr_fit_ok"], x.kerr_fit.get("reason")
    assert abs(out["kerr_khz"] - k) <= 0.1 * k_err and abs(out["kerr_khz_err"] - k_err) <= 0.1 * k_err
    assert out["drive_ref_mhz"] == pytest.approx(drive) and out["n_traces"] == gains.size
    assert np.isnan(out["chi_khz"])
    assert_h5_safe(out)


def test_displacement_gain_sweep_with_qubit_in_e():
    """t2_cavity_displacement.CavityDisplacementGainSweepExperiment with do_g_and_e: g and e rows, drive at
    disp_freq, gain_to_alpha from device.manipulate (mode 1); K, chi and chi' within 3 sigma of the truth."""
    t = 0.05 + 0.04 * np.arange(125)
    ys_g, ys_e = synthetic_rows(t, GAINS, kerr_khz=-20.0, rf=1.0, seed=4, e=E_TRUTH)
    data = dict(gain_list=GAINS, xpts=np.tile(t, (GAINS.size, 1)), g_avgi=ys_g, e_avgi=ys_e)
    cfg = dict(expt=dict(ramsey_freq=1.0, disp_freq=4990.0, do_g_and_e=True),
               device=dict(manipulate=dict(gain_to_alpha=[G2A, 0.0002])))
    x = bare(CavityDisplacementGainSweepExperiment, cfg, data)
    out = x.analyze()
    assert out["kerr_fit_ok"], x.kerr_fit.get("reason")
    assert out["n_traces_e"] == GAINS.size
    assert abs(out["kerr_khz"] + 20.0) < 3 * out["kerr_khz_err"]
    assert abs(out["chi_khz"] - E_TRUTH["chi_khz"]) < 3 * out["chi_khz_err"]
    assert abs(out["chi_prime_khz"] - E_TRUTH["chi_prime_khz"]) < 3 * out["chi_prime_khz_err"]
    assert out["f_mode_mhz"] == pytest.approx(4990.0 + out["detuning_khz"] / 1e3)
    fig = x.display()
    assert [a.get_title() for a in fig.axes] == ["qubit in g", "qubit in e"]
    assert len(fig.axes[1].lines) == 2 * GAINS.size              # data and fit per trace
    plt.close("all")


@pytest.mark.parametrize("cls", [KerrCavityRamseyExperiment, CavityFluxExcursionRamseyExperiment])
@pytest.mark.parametrize("gain_outer", [True, False])
def test_kerr_cavity_ramsey_2d_sweep(cls, gain_outer):
    """qsim KerrCavityRamseyExperiment (and the flux-excursion one, which inherits it): a 2D sweep of displace_gain
    and kerr_length in either order; drive at user_defined_pulse[1], gain_to_alpha of man_mode_no."""
    t, gains, ys, drive, rf, g2a = fixture_sweep("0.40mA")
    swept = ["displace_gain", "kerr_length"] if gain_outer else ["kerr_length", "displace_gain"]
    data = dict(xpts=t, ypts=gains, avgi=ys) if gain_outer else dict(xpts=gains, ypts=t, avgi=ys.T)
    cfg = dict(expt=dict(ramsey_freq=rf, user_defined_pulse=[True, drive, 0, 0.05, 0, 4], man_mode_no=2,
                         swept_params=swept),
               device=dict(manipulate=dict(gain_to_alpha=[1.0, g2a])))
    x = bare(cls, cfg, data)
    out = x.analyze()
    k, k_err = PIN["0.40mA"]
    assert out["kerr_fit_ok"], x.kerr_fit.get("reason")
    assert abs(out["kerr_khz"] - k) <= 0.1 * k_err
    assert [tr[2] for tr in x.kerr_traces] == list(gains)
    assert_h5_safe(out)


def test_kerr_cavity_ramsey_config_from_the_data_file():
    """When cfg has no expt values (an object loaded without them), the run's config saved in the data file is used."""
    t, gains, ys, drive, rf, g2a = fixture_sweep("0.40mA")
    saved = dict(expt=dict(ramsey_freq=rf, user_defined_pulse=[True, drive, 0, 0.05, 0, 4],
                           swept_params=["displace_gain", "kerr_length"]),
                 device=dict(manipulate=dict(gain_to_alpha=[g2a])))
    data = dict(xpts=t, ypts=gains, avgi=ys, attrs=dict(config=json.dumps(saved)))
    x = bare(KerrCavityRamseyExperiment, dict(expt={}, device={}), data)
    assert abs(x.analyze()["kerr_khz"] - PIN["0.40mA"][0]) <= 0.1 * PIN["0.40mA"][1]


def test_floquet_displacement_kerr():
    """FloquetDisplacementKerrExperiment: wait 2 n_cycle_pair floquet_cycle_us, drive at device.manipulate.f_ge of
    man_mode_no."""
    cycle_us, pairs = 0.06, np.arange(0, 42)
    t = 2 * pairs * cycle_us
    ys, _ = synthetic_rows(t, GAINS, kerr_khz=-30.0, rf=1.0, seed=5, detuning_khz=2.0)
    data = dict(xpts=pairs, ypts=GAINS, avgi=ys, floquet_cycle_us=np.float64(cycle_us))
    cfg = dict(expt=dict(ramsey_freq=1.0, man_mode_no=1, swept_params=["displace_gain", "n_cycle_pair"]),
               device=dict(manipulate=dict(gain_to_alpha=[G2A], f_ge=[4979.5])))
    x = bare(FloquetDisplacementKerrExperiment, cfg, data)
    out = x.analyze()
    assert out["kerr_fit_ok"], x.kerr_fit.get("reason")
    assert abs(out["kerr_khz"] + 30.0) < 3 * out["kerr_khz_err"]
    assert abs(out["detuning_khz"] - 2.0) < 3 * out["detuning_khz_err"]
    assert out["drive_ref_mhz"] == pytest.approx(4979.5)
    np.testing.assert_allclose(x.kerr_traces[0][0], t)
