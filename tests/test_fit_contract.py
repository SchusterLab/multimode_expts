"""The fitting contract (fitting/contract.py) and the estimators on it: known truth on synthetic data, calibrated error
bars (the pull (fit - truth) / error spreads by about 1 over noise seeds), the result format (ok, reason, named
values with <name>_err, snr, chi2_red, model curve), and never raising on bad data.
"""
import numpy as np
import pytest

from fitting.contract import Estimate, curve, failed, finite_xy, fit_model, from_fit, judge, result_keys
from fitting.decay import fit_t1
from fitting.error_amplification import check_error_amplification, ea_product, fit_error_amplification
from fitting.models import MODELS, decaysin, exp_decay, gaussian, hanger, lorentzian
from fitting.rabi import fit_amplitude_rabi, fit_length_rabi
from fitting.ramsey import fit_ramsey
from fitting.single_shot import fit_single_shot
from fitting.spectroscopy import fit_lorentzian, fit_resonator

RNG = np.random.default_rng
SEEDS = range(40)


def pull_stats(pulls):
    pulls = np.asarray(pulls, float)
    assert np.all(np.isfinite(pulls))
    return float(np.mean(pulls)), float(np.std(pulls))


def assert_calibrated(pulls, lo=0.65):
    """40 seeds: the std of the pulls has a standard error of about 0.11, the mean about 0.16; the limits are about
    3.5 standard errors, so 8 such tests rarely fail by chance (150 seeds of the amplitude Rabi: mean -0.07, std
    0.97)."""
    m, s = pull_stats(pulls)
    assert lo < s < 1.4 and abs(m) < 0.6, (m, s)


# ------------------------------------------------------------------------------------------------- the machinery
def test_fit_model_matches_curve_fit_and_its_errors():
    from scipy.optimize import curve_fit
    t = np.linspace(0, 500, 100)
    y = 1 + 2 * np.exp(-t / 120) + 0.05 * RNG(1).standard_normal(t.size)
    fit, why = fit_model("exp_decay", t, y, [dict(offset=1, amp=1, T1=100)], bounds=dict(T1=(0.5, 5e4)))
    p, c = curve_fit(lambda t, o, a, T: o + a * np.exp(-t / T), t, y, p0=[1, 1, 100])
    assert why == "" and fit.var_names == ("offset", "amp", "T1")
    assert [fit.values[k] for k in ("offset", "amp", "T1")] == pytest.approx(p, rel=1e-6)
    assert [fit.errors[k] for k in ("offset", "amp", "T1")] == pytest.approx(np.sqrt(np.diag(c)), rel=1e-4)
    # propagation: the error of 1 / T1 is T1_err / T1^2
    assert fit.propagate(lambda T1, **_: 1 / T1) == pytest.approx(fit.errors["T1"] / fit.values["T1"] ** 2, rel=1e-4)


def test_fit_model_lowest_residual_start_wins_and_fixed_parameters_stay():
    x = np.linspace(-5, 5, 201)
    y = lorentzian(x, 0.0, 1.0, 2.0, 0.3) + 0.02 * RNG(2).standard_normal(x.size)
    bad, good = dict(offset=0, height=1, f0=-3, width=0.3), dict(offset=0, height=1, f0=1.9, width=0.3)
    fit, _ = fit_model("lorentzian", x, y, [bad, good])
    assert fit.values["f0"] == pytest.approx(2.0, abs=0.01)
    fit, _ = fit_model("decaysin", x, decaysin(x, 1, 0.3, 10, 4, 0, x0=-5), [dict(amp=1, freq=0.3, phase_deg=0,
                                                                               decay=3, offset=0)], fixed=dict(x0=-5))
    assert fit.values["x0"] == -5 and np.isnan(fit.errors["x0"]) and "x0" not in fit.var_names


def test_fit_model_reports_instead_of_raising():
    x = np.linspace(0, 1, 20)
    fit, why = fit_model("exp_decay", x, np.full(20, np.nan), [dict(offset=0, amp=1, T1=1)])
    assert fit is None and why


def test_result_format_and_curve():
    class K(Estimate, total=False):
        T1: float
        T1_err: float
        n: int
        note: str
    keys = result_keys(K)
    assert {"ok", "reason", "rule", "model", "snr", "chi2_red", "n_points", "T1", "T1_err"} <= set(keys)
    f = failed(K, "T1", "why")
    assert f["ok"] is False and f["reason"] == "why" and np.isnan(f["T1"]) and f["n"] == 0 and f["note"] == ""
    assert np.all(np.isnan(curve(f, [1.0, 2.0])))
    t = np.linspace(0, 300, 60)
    y = exp_decay(t, 0.5, 2.0, 80.0) + 0.01 * RNG(3).standard_normal(t.size)
    fit, _ = fit_model("exp_decay", t, y, [dict(offset=0, amp=1, T1=50)])
    r = from_fit(K, "T1", fit, t, y, amp=fit.values["amp"])
    assert r["ok"] and r["model"] == "exp_decay" and r["n_points"] == 60
    assert np.allclose(curve(r, t), fit.yfit)
    assert 0.6 < r["chi2_red"] < 1.6          # the model describes the data down to the white noise
    assert judge(dict(r), "too short")["ok"] is False and judge(dict(r), "")["ok"] is True


def test_every_model_draws_from_its_named_parameters():
    import inspect
    for name, f in MODELS.items():
        names = list(inspect.signature(f).parameters)[1:]
        r = {n: 1.0 for n in names} | dict(model=name, f0=5.0, center=5.0, Qi=1e3, Qe=1e3)
        assert np.all(np.isfinite(curve(r, np.linspace(0, 10, 11)))), name


@pytest.mark.parametrize("y", [np.full(30, np.nan), np.ones(30), np.arange(3.0), "abc"])
@pytest.mark.parametrize("fn", [fit_t1, fit_amplitude_rabi, fit_length_rabi, fit_lorentzian, fit_resonator,
                                fit_error_amplification, lambda x, y: fit_ramsey(x, y, 1.0)])
def test_estimators_never_raise_on_bad_data(fn, y):
    x = np.linspace(0, 10, np.size(y)) if not isinstance(y, str) else "x"
    r = fn(x, y)
    assert r["ok"] is False and isinstance(r["reason"], str) and r["reason"]
    assert all(isinstance(v, (bool, int, float, str, np.ndarray, type(None))) for v in r.values())


def test_finite_xy():
    assert finite_xy([1, 2, 3], [1, 2])[2].startswith("x has 3")
    assert finite_xy(np.arange(6.0), np.ones(6))[2] == "y is constant (no signal)"


# ------------------------------------------------------------------------------- known truth, calibrated errors
def test_t1_truth_and_pull():
    t = np.linspace(0, 500, 51)
    pulls = []
    for s in SEEDS:
        r = fit_t1(t, exp_decay(t, 2.0, -6.0, 100.0) + 0.1 * RNG(s).standard_normal(t.size))
        assert r["ok"] and r["model"] == "exp_decay"
        pulls.append((r["T1"] - 100) / r["T1_err"])
    assert_calibrated(pulls)


def test_amplitude_rabi_truth_and_pull():
    g = np.linspace(0, 24000, 61)
    pulls = []
    for s in SEEDS:
        y = -2.0 - 3.0 * np.cos(np.pi * g / 7000.0) + 0.15 * RNG(s).standard_normal(g.size)
        r = fit_amplitude_rabi(g, y)
        assert r["ok"], r["reason"]
        pulls.append((r["pi_gain"] - 7000) / r["pi_gain_err"])
        assert abs(r["hpi_gain"] - 3500) < 4 * r["hpi_gain_err"]
    assert_calibrated(pulls)


def test_length_rabi_truth_and_pull():
    t = 0.02 + 0.025 * np.arange(61)
    pulls = []
    for s in SEEDS:
        y = -2 + 3.0 * np.sin(2 * np.pi * t + np.pi / 2) * np.exp(-t / 20) + 0.1 * RNG(s).standard_normal(t.size)
        r = fit_length_rabi(t, y, levels=(-6.0, 1.0))
        assert r["ok"], r["reason"]
        pulls.append((r["pi_length"] - 0.5) / r["pi_length_err"])
    assert_calibrated(pulls)
    # the depth is the amplitude at the first point (x0 = t[0]) over the readout span
    assert r["depth"] == pytest.approx(2 * 3.0 * np.exp(-t[0] / 20) / 7, rel=0.03)


def test_ramsey_truth_and_pull():
    t = 0.02 + 0.05 * np.arange(201)
    pulls = []
    for s in SEEDS:
        y = -2 + 3 * np.cos(2 * np.pi * 0.53 * t + 0.4) * np.exp(-t / 8) + 0.15 * RNG(s).standard_normal(t.size)
        r = fit_ramsey(t, y, 0.5)
        assert r["ok"] and r["envelope"] == "exp"
        pulls.append((r["freq"] - 0.53) / r["freq_err"])
        assert r["f_adjust"] == pytest.approx(-0.03, abs=5e-3) and r["f_adjust_err"] == r["freq_err"]
    assert_calibrated(pulls)


def test_ramsey_gaussian_envelope_wins_on_gaussian_decay():
    t = 0.05 * np.arange(201)
    y = 3 * np.cos(2 * np.pi * 0.5 * t) * np.exp(-(t / 5) ** 2) + 0.05 * RNG(1).standard_normal(t.size)
    r = fit_ramsey(t, y, 0.6)
    assert r["envelope"] == "gauss" and r["model"] == "gaussdecaysin" and r["decay"] == pytest.approx(5, rel=0.05)


def test_lorentzian_truth_and_pull():
    f = np.linspace(3553, 3573, 201)
    pulls = []
    for s in SEEDS:
        r = fit_lorentzian(f, -6 + lorentzian(f, 0, -1.5, 3563.0, 0.2) + 0.08 * RNG(s).standard_normal(f.size))
        assert r["ok"] and r["height"] < 0
        pulls.append((r["f0"] - 3563.0) / r["f0_err"])
    assert_calibrated(pulls)


def test_resonator_truth_and_pull():
    f = np.linspace(745, 757, 101)
    pulls = []
    for s in SEEDS:
        y = hanger(f, 750.3, 5000.0, 1500.0, 0.6, 4.0, 6.0, -0.15) + 0.05 * RNG(s).standard_normal(f.size)
        r = fit_resonator(f, y)
        assert r["ok"], r["reason"]
        pulls.append((r["f0"] - 750.3) / r["f0_err"])
    # the hanger's f0 error is conservative: the pull spread is about 0.67, the same as scipy's curve_fit started at
    # the truth gives (the linearised error of this strongly correlated model overestimates the spread)
    m, sd = pull_stats(pulls)
    assert 0.5 < sd < 1.1 and abs(m) < 0.6, (m, sd)
    kappa = 750.3 * (1 / 5000 + 1 / 1500)
    assert abs(r["width"] - kappa) < 4 * r["width_err"]


def test_error_amplification_truth_and_pull():
    x = np.linspace(1985.7, 1986.3, 51)
    pulls = []
    for s in SEEDS:
        prod = gaussian(x, 0.02, 0.95, 1985.95, 0.05) + 0.02 * RNG(s).standard_normal(x.size)
        r = fit_error_amplification(x, prod)
        assert r["ok"] and r["r2"] > 0.95
        pulls.append((r["center"] - 1985.95) / r["center_err"])
    assert_calibrated(pulls)
    assert check_error_amplification(r) == ("", False)


def test_error_amplification_product_and_spike():
    rows = np.array([[0.0, 1.0, 0.5], [0.0, 1.0, 1.0]])        # levels Ig 0, Ie 1, right state e
    assert ea_product(rows, (0.0, 1.0), "e") == pytest.approx([0, 1, 0.5])
    x = np.linspace(1997.9, 1998.29, 50)
    prod = 0.5 * np.exp(-(x - 1998.09) ** 2 / (2 * 0.015 ** 2)) + 0.03 + 0.01 * RNG(1).standard_normal(50)
    prod[0] = 1.0
    r = fit_error_amplification(x, prod, drop_spike=True)
    assert r["first_point_dropped"] and r["n_points"] == 49 and abs(r["center"] - 1998.09) < 0.005
    assert abs(fit_error_amplification(x, prod)["center"] - 1998.09) > 0.05


def test_single_shot_truth_and_binomial_errors():
    pulls = []
    for s in SEEDS:
        rng = RNG(s)
        n = 2000
        g = np.where(rng.random(n) < 0.05, 8, 0) + rng.standard_normal(n) + 1j * rng.standard_normal(n)
        e = np.where(rng.random(n) < 0.05, 0, 8) + rng.standard_normal(n) + 1j * rng.standard_normal(n)
        r = fit_single_shot(g.real, g.imag, e.real, e.imag)
        assert r["ok"] and r["model"] == "" and r["snr"] == r["separation_widths"]
        pulls.append((r["p_e_given_g"] - 0.05 - 3e-5) / r["p_e_given_g_err"])
    m, sd = pull_stats(pulls)
    # the threshold is chosen on the same shots (a slight optimism), so the spread is allowed to be a bit narrow
    assert 0.6 < sd < 1.3 and abs(m) < 0.6, (m, sd)


def test_check_reasons_carry_a_code():
    """A check's reason is text for people and a code for programs (fitting.quality.Why): it compares, formats and
    pickles as the text, and the code survives a pickle."""
    import pickle

    from fitting.quality import EDGE, Why, code_of, first_failure
    w = first_failure([(True, "fine", EDGE), (False, "centre at the edge", EDGE)])
    assert w == "centre at the edge" and isinstance(w, str) and w.code == EDGE and code_of(w) == EDGE
    assert pickle.loads(pickle.dumps(w)).code == EDGE and code_of("plain text") == ""
    assert first_failure([(False, "no code")]) == "no code" and code_of(first_failure([(False, "no code")])) == ""
    assert isinstance(Why("x", "noise"), str)
