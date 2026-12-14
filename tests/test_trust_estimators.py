"""Trust-rule estimators (fitting/single_shot.py, rabi.py, ramsey.py, decay.py, spectroscopy.py): synthetic data with
a known truth (the estimate is right and ok), failure cases (no signal, feature at the edge, unresolved scale, ...:
not ok, with the reason of the check that failed), and the contract (never raises, flat dict, ok + reason).
The real-run pins are in tests/test_trust_replay.py; the Experiment wiring in tests/test_trust_experiments.py.
"""
import numpy as np
import pytest

from fitting import fitting as fitter
from fitting.decay import exp_decay, fit_t1, parity_decay
from fitting.quality import noise_sigma, result_scalars, snr
from fitting.rabi import fit_amplitude_rabi, fit_length_rabi, pi_hpi_from_phase
from fitting.ramsey import DISPLACEMENT_RAMSEY_TRUST, fit_phase_fringe, fit_ramsey, fringe
from fitting.single_shot import assess_single_shot, best_threshold
from fitting.spectroscopy import fit_lorentzian, fit_resonator, fit_stark_rows
from theory.cavity_kerr import rigid_ramsey_p0

RNG = np.random.default_rng


# ------------------------------------------------------------------------------------------------------- shared
def test_snr_and_noise_sigma():
    t = np.linspace(0, 10, 401)
    clean = 3 * np.sin(2 * np.pi * 0.7 * t)
    y = clean + 0.1 * RNG(0).standard_normal(t.size)
    assert snr(y, clean, 3) == pytest.approx(30, rel=0.15)
    assert noise_sigma(y) == pytest.approx(0.1, rel=0.2)          # the smooth sine adds little
    assert snr(np.ones(5), np.ones(5), 1) == 0.0                     # flat data: no feature
    assert result_scalars(dict(ok=True, reason="", a=1, b="s", _p=[1]), "x_") == {"x_ok": 1.0, "x_a": 1.0}


@pytest.mark.parametrize("fn,args", [
    (assess_single_shot, ([1, 2], [1, 2], [3, 4], [3, 4])),
    (fit_amplitude_rabi, ([1, 2, 3], [1, 2, 3])),
    (fit_ramsey, (np.arange(20.0), np.zeros(20), 0.5)),
    (fit_t1, (np.arange(20.0), np.full(20, np.nan))),
    (fit_lorentzian, ("a", "b")),
    (fit_resonator, (np.arange(5.0), np.arange(6.0))),
])
def test_bad_input_never_raises(fn, args):
    r = fn(*args)
    assert r["ok"] is False and isinstance(r["reason"], str) and r["reason"]


# ------------------------------------------------------------------------------------------------------- single shot
def blobs(n=3000, sep=8.0, sigma=1.2, angle_deg=0.0, thermal=0.02, pi_err=0.03, seed=1):
    """g at the origin, e at sep along angle_deg; a fraction of g shots in e (thermal) and of e shots in g."""
    rng = RNG(seed)
    ce = sep * np.exp(1j * np.radians(angle_deg))
    g = np.where(rng.random(n) < thermal, ce, 0) + sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    e = np.where(rng.random(n) < pi_err, 0, ce) + sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return g.real, g.imag, e.real, e.imag


def test_single_shot_known_truth():
    r = assess_single_shot(*blobs(angle_deg=37.0))
    assert r["ok"], r["reason"]
    assert r["angle_deg"] == pytest.approx(37.0, abs=2.0)
    assert r["separation_widths"] == pytest.approx(8 / 1.2, rel=0.1)
    assert r["p_e_given_g"] == pytest.approx(0.02 + 0.0004, abs=0.01)      # thermal + Gaussian tail past the midpoint
    assert r["p_g_given_e"] == pytest.approx(0.03 + 0.0004, abs=0.01)
    assert r["fidelity"] == pytest.approx(1 - 0.05, abs=0.015)


def test_single_shot_rotation_invariant():
    a = assess_single_shot(*blobs(angle_deg=0.0))
    b = assess_single_shot(*blobs(angle_deg=123.0))
    assert a["fidelity"] == pytest.approx(b["fidelity"], abs=0.01)
    assert a["separation_widths"] == pytest.approx(b["separation_widths"], rel=0.05)


def test_best_threshold_exact():
    thr, fid, p_eg, p_ge = best_threshold([0, 1, 2, 2.2], [2.5, 4, 5, 6])
    assert 2.2 < thr < 2.5 and fid == 1.0 and p_eg == 0 and p_ge == 0
    thr, fid, p_eg, p_ge = best_threshold([0, 1, 2, 3], [2.5, 4, 5, 6])      # one shot on the wrong side
    assert fid == 0.75 and p_eg + p_ge == 0.25


@pytest.mark.parametrize("kw,reason", [
    (dict(sep=2.0), "not separated"),
    (dict(pi_err=0.35), "P(e|e)"),
    (dict(thermal=0.35), "P(g|g)"),
    (dict(sep=40.0, thermal=0.0, pi_err=0.0, sigma=0.5), "too perfect"),
])
def test_single_shot_failures(kw, reason):
    r = assess_single_shot(*blobs(**kw))
    assert not r["ok"] and reason in r["reason"]


def test_single_shot_fidelity_floor():
    """guan 12-13: on bf5 a fidelity below ~0.75 means something is wrong, even when each blob holds most shots."""
    kw = dict(thermal=0.12, pi_err=0.15)                    # P(g|g) ~ 0.88, P(e|e) ~ 0.85, F ~ 0.73
    r = assess_single_shot(*blobs(**kw))
    assert not r["ok"] and "fidelity" in r["reason"], r
    assert assess_single_shot(*blobs(**kw), min_fid=None)["ok"]
    assert assess_single_shot(*blobs(thermal=0.08, pi_err=0.10))["ok"]     # F ~ 0.82


def test_single_shot_too_few_shots():
    r = assess_single_shot(*blobs(n=20))
    assert not r["ok"] and "at least" in r["reason"]


# ------------------------------------------------------------------------------------------------------- Rabi
def rabi(pi=7000.0, start=0.0, stop=24000.0, n=61, amp=3.0, noise=0.15, phase0=0.0, decay=1e5, seed=2):
    """Starts at its minimum (ground state) for phase0 = 0: y = off - amp cos(pi g / pi_gain + phase0) env."""
    g = np.linspace(start, stop, n)
    y = -2.0 - amp * np.cos(np.pi * g / pi + phase0) * np.exp(-g / decay) + noise * RNG(seed).standard_normal(n)
    return g, y


def test_pi_hpi_from_phase():
    # y = sin(2 pi f g - 90): starts at the minimum, pi at 1 / (2 f), pi/2 at 1 / (4 f)
    assert pi_hpi_from_phase(1e-4, -90) == pytest.approx((5000, 2500))
    assert pi_hpi_from_phase(1e-4, 90) == pytest.approx((5000, 2500))      # starts at the maximum
    assert pi_hpi_from_phase(1e-4, 270) == pytest.approx(pi_hpi_from_phase(1e-4, -90))


def test_rabi_known_truth():
    r = fit_amplitude_rabi(*rabi())
    assert r["ok"], r["reason"]
    assert r["pi_gain"] == pytest.approx(7000, rel=0.01)
    assert r["hpi_gain"] == pytest.approx(3500, rel=0.02)
    assert r["snr"] > 10


@pytest.mark.parametrize("kw,reason", [
    (dict(stop=6000.0, n=31), "outside the scan"),            # the pi gain is past the end
    (dict(amp=0.05, noise=0.3), ""),                          # no oscillation: some check fails
    (dict(phase0=np.pi / 2), "does not start at an extremum"),
])
def test_rabi_failures(kw, reason):
    r = fit_amplitude_rabi(*rabi(**kw))
    assert not r["ok"] and reason in r["reason"]


def test_rabi_noise_only():
    g = np.linspace(0, 24000, 61)
    r = fit_amplitude_rabi(g, RNG(3).standard_normal(61))
    assert not r["ok"]


# ------------------------------------------------------------------------------------------------------- Ramsey
def ramsey(f=0.53, rf=0.5, t2=8.0, n=201, step=0.05, amp=3.0, noise=0.15, seed=4):
    t = 0.02 + step * np.arange(n)
    y = -2 + amp * np.cos(2 * np.pi * f * t + 0.4) * np.exp(-t / t2) + noise * RNG(seed).standard_normal(n)
    return t, y, rf


def test_ramsey_known_truth_and_pull():
    pulls = []
    for seed in range(8):
        r = fit_ramsey(*ramsey(seed=seed))
        assert r["ok"], r["reason"]
        pulls.append((r["freq"] - 0.53) / r["freq_err"])
        assert r["f_adjust"] == pytest.approx(0.5 - 0.53, abs=5e-3)
    assert np.std(pulls) < 2.5 and abs(np.mean(pulls)) < 2.0


def test_ramsey_long_scan_many_fringes():
    """376 points at 8 us, fringe 0.032 MHz: 96 fringes in the scan. fitdecaysin capped f at 50 / scan before
    (2026-12-13), so the storage Ramsey runs of 12-12 did not fit; the cap is now the Nyquist frequency."""
    t = 8.0 * np.arange(376)
    y = -2 + 2 * np.cos(2 * np.pi * 0.032 * t) * np.exp(-t / 900) + 0.3 * RNG(5).standard_normal(t.size)
    r = fit_ramsey(t, y, 0.02)
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(0.032, rel=1e-3)


def test_decaysin_frequency_bound_unchanged_for_short_scans():
    from fitting.fitting import _max_freq
    x = np.linspace(0, 10, 101)
    assert _max_freq(x, 10.0) == pytest.approx(5.0)      # 50 / span = Nyquist at 101 points
    x = np.linspace(0, 10, 41)
    assert _max_freq(x, 10.0) == pytest.approx(5.0)      # 50 / span wins below 101 points
    x = np.linspace(0, 10, 401)
    assert _max_freq(x, 10.0) == pytest.approx(20.0)     # Nyquist above


@pytest.mark.parametrize("kw,reason", [
    (dict(f=0.3, rf=0.1), "outside"),                     # 3 x ramsey_freq: the detuning sign is ambiguous
    (dict(amp=0.05, noise=0.5), ""),                      # no fringe
    (dict(t2=0.06), ""),                                  # gone within two points
    (dict(f=0.04, rf=0.04, n=101, step=0.1, t2=200.0), "fringe periods"),   # 0.4 periods in 10 us: no turning point
])
def test_ramsey_failures(kw, reason):
    r = fit_ramsey(*ramsey(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


def test_ramsey_past_the_first_turning_point():
    """0.75 fringe periods with a slow decay (the ladder Ramsey scans of autocal): the turning point is in the scan,
    the frequency is resolved, the rule passes and finds the true frequency."""
    r = fit_ramsey(*ramsey(f=0.075, rf=0.1, n=101, step=0.1, t2=200.0))
    assert r["ok"], r["reason"]
    assert 0.5 < r["periods"] < 1 and abs(r["freq"] - 0.075) < 3 * r["freq_err"]


def test_ramsey_zero_detuning():
    t, y, _ = ramsey()
    r = fit_ramsey(t, y, 0.0)
    assert not r["ok"] and "ramsey_freq = 0" in r["reason"]


def test_displacement_ramsey_white_snr():
    """A large-|alpha| displacement Ramsey is a train of narrow peaks, not a sine: the residual of a sine fit is the
    harmonics. snr_noise='white' measures the fringe against the trace's white noise instead."""
    t = 0.05 + 0.04 * np.arange(125)
    p0 = rigid_ramsey_p0(t, 2.5, -1.0, 0.3)                     # fringe at 1 MHz, |alpha|^2 = 2.5
    y = -6 + 7 * p0 + 0.25 * RNG(6).standard_normal(t.size)
    plain = fit_ramsey(t, y, 1.0)
    white = fit_ramsey(t, y, 1.0, **DISPLACEMENT_RAMSEY_TRUST)
    assert white["ok"], white["reason"]
    assert white["snr"] > plain["snr"]
    assert white["freq"] == pytest.approx(1.0, abs=0.02)
    noise = fit_ramsey(t, -6 + 0.25 * RNG(7).standard_normal(t.size), 1.0, **DISPLACEMENT_RAMSEY_TRUST)
    assert not noise["ok"]


# ------------------------------------------------------------------------------------------------------- T1
def t1_trace(T=100.0, stop=500.0, n=51, model="exp", fock=1, noise=0.1, seed=8):
    t = np.linspace(0, stop, n)
    y = exp_decay(t, 2.0, -6.0, T) if model == "exp" else parity_decay(t, -1.0, 3.0, T, fock)
    return t, y + noise * RNG(seed).standard_normal(n)


@pytest.mark.parametrize("model,fock", [("exp", 1), ("parity", 1), ("parity", 2)])
def test_t1_known_truth(model, fock):
    r = fit_t1(*t1_trace(model=model, fock=fock), model=model, fock=fock)
    assert r["ok"], r["reason"]
    assert abs(r["T1"] - 100) < 4 * r["T1_err"] and r["T1_err"] < 10


@pytest.mark.parametrize("kw,reason", [
    (dict(T=8.0), "too short"),                            # under two steps of 10 us
    (dict(noise=4.0), ""),                                 # buried in noise
])
def test_t1_failures(kw, reason):
    r = fit_t1(*t1_trace(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


@pytest.mark.parametrize("seed", range(10))
def test_t1_unresolved_long_decay(seed):
    """True T1 10 x the scan: the trace is nearly a line, amp and T1 are degenerate. Either T1 runs out of the scan
    or its error is large; some noise draws gave T1 = 300 +- 135 us, which a 50 % error limit let through."""
    r = fit_t1(*t1_trace(T=5000.0, seed=seed))
    assert not r["ok"]


def test_t1_bad_model():
    assert "model" in fit_t1(*t1_trace(), model="gauss")["reason"]
    assert "fock" in fit_t1(*t1_trace(), model="parity", fock=3)["reason"]


# ------------------------------------------------------------------------------------------------------- spectroscopy
def line(f0=3563.0, w=0.2, height=1.5, lo=3553.0, hi=3573.0, n=201, noise=0.08, seed=9):
    f = np.linspace(lo, hi, n)
    return f, -6 + fitter.lorfunc(f, 0, height, f0, w) + noise * RNG(seed).standard_normal(n)


@pytest.mark.parametrize("height", [1.5, -1.5])
def test_lorentzian_known_truth(height):
    r = fit_lorentzian(*line(height=height))
    assert r["ok"], r["reason"]
    assert abs(r["f0"] - 3563.0) < 4 * r["f0_err"] and r["f0_err"] < 0.05
    assert r["width"] == pytest.approx(0.2, rel=0.15) and np.sign(r["height"]) == np.sign(height)


@pytest.mark.parametrize("kw,reason", [
    (dict(f0=3572.8), "edge"),
    (dict(height=0.05, noise=0.2), ""),
    (dict(w=6.0), "width"),
])
def test_lorentzian_failures(kw, reason):
    r = fit_lorentzian(*line(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


def test_lorentzian_one_point_spike():
    f, y = line(height=0.0)
    y[100] += 3.0                       # one glitch, no line
    r = fit_lorentzian(f, y)
    assert not r["ok"]


def hanger(f0=750.3, qi=5000.0, qe=1500.0, phi=0.6, lo=745.0, hi=757.0, n=101, noise=0.05, seed=10):
    f = np.linspace(lo, hi, n)
    y = fitter.hangerS21func_sloped(f, f0, qi, qe, phi, 4.0, 6.0, -0.15)
    return f, y + noise * RNG(seed).standard_normal(n)


def test_resonator_known_truth():
    r = fit_resonator(*hanger())
    assert r["ok"], r["reason"]
    assert r["f0"] == pytest.approx(750.3, abs=0.05)
    assert r["width"] == pytest.approx(750.3 * (1 / 5000 + 1 / 1500), rel=0.15)


def test_resonator_off_window():
    r = fit_resonator(*hanger(f0=744.0))
    assert not r["ok"]


def test_t1_beyond_three_scans_even_when_precise():
    """Low noise: T1 = 6 x the scan is fitted with a small error, but the scan does not cover it (the extrapolated
    T1 depends on the model being exactly exponential); only the 3 x scan limit refuses it."""
    r = fit_t1(*t1_trace(T=3000.0, noise=0.002))
    assert r["T1_err"] < 0.25 * r["T1"]
    assert not r["ok"] and "not resolved" in r["reason"], r["reason"]


def test_resonator_half_line_in_the_scan():
    """An asymmetric hanger (Fano: dip, then peak 0.67 MHz higher) whose peak lies in the last 5 % of the scan.
    The fit puts f0 between dip and peak, inside the trusted window, so the centre test alone passes; but the
    line is not covered (12-11 run cx2tv). The model-extremum test refuses it."""
    full = fit_resonator(*hanger(phi=-0.9, noise=0.03))
    assert full["ok"], full["reason"]
    assert full["_extrema"] == pytest.approx([750.06, 750.73], abs=0.02)
    r = fit_resonator(*hanger(phi=-0.9, lo=745.0, hi=750.9, n=60, noise=0.03))
    assert r["f0"] == pytest.approx(750.3, abs=0.05) and r["f0"] < r["hi"] - 0.05 * (r["hi"] - r["lo"])
    assert not r["ok"] and "part of the line is outside the scan" in r["reason"], r["reason"]


def test_line_features_fit_off_the_feature():
    """The data's largest feature must be at a model extremum: a model line 5 MHz away from the data's peak fails."""
    from fitting.spectroscopy import _feature_checks, line_features
    f, y = line()
    ext, dev, f_data = line_features(f[1:-1], y[1:-1], lambda u: fitter.lorfunc(u, -6, 1.5, 3568.0, 0.2), 0.4)
    assert f_data == pytest.approx(3563.0, abs=0.1) and ext == pytest.approx([3568.0], abs=0.01)
    checks = _feature_checks(ext, f_data, 0.4, f[1], f[-2], f[1] - f[0], 0.05)
    assert [ok for ok, _ in checks] == [True, True, False]
    ext, dev, f_data = line_features(f[1:-1], y[1:-1], lambda u: fitter.lorfunc(u, -6, 1.5, 3563.0, 0.2), 0.4)
    assert all(ok for ok, _ in _feature_checks(ext, f_data, 0.4, f[1], f[-2], f[1] - f[0], 0.05))


def test_lorentzian_single_outlier_does_not_take_the_fit():
    """One glitch point twice as tall as the line, 6 MHz away (12-12/13 storage spectra cty3y.2, cgr6j): the start
    at the 3-point running median finds the real line, and the fit with the lowest residual wins."""
    f, y = line(w=0.4)
    y = y.copy()
    y[np.argmin(np.abs(f - 3569.0))] -= 3.0
    r = fit_lorentzian(f, y)
    assert r["ok"], r["reason"]
    assert r["f0"] == pytest.approx(3563.0, abs=0.05)


def test_lorentzian_line_two_points_wide():
    """A deep line about two scan points wide next to a broad shallow dip (12-13 storage spectrum c9ced): the data
    feature is the deep line (3-point running mean; a running median would remove it), the fit sits on it."""
    f = np.linspace(870.0, 890.0, 251)                       # step 0.08 MHz; line on the point 878.96
    y = (-0.3 + fitter.lorfunc(f, 0, -3.0, 878.96, 0.045) + fitter.lorfunc(f, 0, -1.2, 878.2, 0.3)
         + 0.1 * RNG(3).standard_normal(f.size))
    r = fit_lorentzian(f, y)
    assert r["ok"], r["reason"]
    assert r["f0"] == pytest.approx(878.96, abs=0.02) and abs(r["feature_f"] - 878.96) <= 0.08


# ---- length Rabi (f0-g1 sideband) ----------------------------------------------------------------------------------
def length_rabi(pi=0.5, phase_deg=90.0, step=0.025, n=61, amp=3.0, noise=0.1, decay=20.0, seed=11):
    t = 0.02 + step * np.arange(n)
    y = -2 + amp * np.sin(2 * np.pi * t / (2 * pi) + np.radians(phase_deg)) * np.exp(-t / decay)
    return t, y + noise * RNG(seed).standard_normal(n)


def test_length_rabi_known_truth_and_pull():
    pulls = []
    for seed in range(8):
        r = fit_length_rabi(*length_rabi(seed=seed))
        assert r["ok"], r["reason"]
        assert r["pi_length"] == pytest.approx(0.5, abs=0.01) and r["hpi_length"] == pytest.approx(0.25, abs=0.01)
        pulls.append((r["freq"] - 1.0) / r["freq_err"])
    assert np.std(pulls) < 2.5


@pytest.mark.parametrize("kw,reason", [
    (dict(pi=0.14, step=0.05), "too fast for the scan step"),       # 5.6 points per period (cc75h: 4.9)
    (dict(phase_deg=10.0), "does not start at an extremum"),
    (dict(amp=0.1, noise=0.5), ""),                                 # no oscillation
    (dict(pi=3.0), "outside the scan"),                             # pi beyond the 1.5 us scan
])
def test_length_rabi_failures(kw, reason):
    r = fit_length_rabi(*length_rabi(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


# ---- Ramsey phase fringe (CavityModeRamsey sweep='phase') ----------------------------------------------------------
def phase_fringe(n=12, amp=2.0, phase0=72.0, noise=0.2, span=360.0, seed=21):
    ph = span / n * np.arange(n)
    return ph, fringe(ph, -4.0, amp, phase0) + noise * RNG(seed).standard_normal(n)


def test_phase_fringe_known_truth_and_pull():
    pulls = []
    for seed in range(20):
        r = fit_phase_fringe(*phase_fringe(seed=seed))
        assert r["ok"], r["reason"]
        pulls.append(((r["fringe_phase_deg"] - 72.0 + 180) % 360 - 180) / r["fringe_phase_err_deg"])
    assert abs(r["fringe_amp"] - 2.0) < 4 * r["fringe_amp_err"]
    assert 0.5 < np.std(pulls) < 2.0


@pytest.mark.parametrize("kw,reason", [
    (dict(amp=0.1), "no resolved fringe"),                      # coherence gone: phase0 is noise
    (dict(n=12, span=180.0), "gap"),                            # half the circle: 195 deg gap
    (dict(n=5), "phases, need"),
])
def test_phase_fringe_failures(kw, reason):
    r = fit_phase_fringe(*phase_fringe(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


# ---- readout efficiency: measurement-induced dephasing and SNR per gain ---------------------------------------------
def dephasing_data(gains, k=1e-3, amp=3.0, noise=0.08, nph=12, seed=31):
    rng = RNG(seed)
    th = np.radians(360.0 * np.arange(nph) / nph)
    C = np.exp(-k * np.asarray(gains, float)[:, None] ** 2)
    stark = 2e-4 * np.asarray(gains, float)[:, None] ** 2
    z = (-1 + 0.5j) + (0.8 + 0.6j) * amp * C * np.cos(th[None, :] + stark)
    z = z + noise * (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape))
    return dict(gains=np.asarray(gains, float), phases_deg=np.degrees(th), avgi=z.real, avgq=z.imag)


def test_dephasing_known_truth():
    from fitting.readout_efficiency import assess_dephasing, fit_dephasing
    d = dephasing_data(np.linspace(0, 48, 13))
    r = assess_dephasing(d["gains"], fit_dephasing(d))
    assert r["ok"], r["reason"]
    assert abs(r["beta_per_gain2"] - 1e-3) < 3 * r["beta_per_gain2_err"]


@pytest.mark.parametrize("gains,kw,reason", [
    (np.linspace(0, 800, 13), {}, "decay not resolved"),          # c3n6x: gone at the first non-zero gain
    (np.linspace(0, 12, 13), {}, "reaches beta"),                 # beta 0.14 at the top: k not measured
    (np.linspace(0, 48, 13), dict(amp=0.2), "zero-gain fringe"),  # no fringe at gain 0
])
def test_dephasing_failures(gains, kw, reason):
    from fitting.readout_efficiency import assess_dephasing, fit_dephasing
    d = dephasing_data(gains, **kw)
    r = assess_dephasing(d["gains"], fit_dephasing(d))
    assert not r["ok"] and reason in r["reason"], r["reason"]


def snr_data(gains, s=0.015, sat=None, n=2000, seed=41):
    """Single shots of g and e: separation s x gain (or sat x tanh(s gain / sat): a compressing chain), sigma 1."""
    rng = RNG(seed)
    out = {k: [] for k in ("Ig", "Qg", "Ie", "Qe")}
    for g in gains:
        sep = s * g if sat is None else sat * np.tanh(s * g / sat)
        for st, mu in (("g", 0.0), ("e", sep)):
            z = mu + rng.standard_normal(n) + 1j * rng.standard_normal(n)
            out[f"I{st}"].append(z.real)
            out[f"Q{st}"].append(z.imag)
    return dict(gains=np.asarray(gains, float), **{k: np.asarray(v) for k, v in out.items()})


def test_snr_known_truth():
    from fitting.readout_efficiency import assess_snr, fit_snr
    d = snr_data([50, 100, 150, 200, 300])
    r = assess_snr(d["gains"], fit_snr(d))
    assert r["ok"], r["reason"]
    assert abs(r["snr_per_gain"] - 0.015) < 3 * r["snr_per_gain_err"]


def test_snr_compression_is_refused():
    """cy65r / cmck9: SNR stops growing with gain; s from all gains is biased low."""
    from fitting.readout_efficiency import assess_snr, fit_snr
    d = snr_data([50, 100, 150, 200, 300, 400], sat=3.0)
    r = assess_snr(d["gains"], fit_snr(d))
    assert not r["ok"] and "not proportional" in r["reason"], r["reason"]


# ---- AC Stark shift map ----------------------------------------------------------------------------------------------
def stark_map(gains=(0, 430, 860, 1290, 1720), chi=-3e-8, empty_row=None, seed=51):
    f = np.linspace(3561.8, 3564.2, 61)
    rows = []
    for i, g in enumerate(gains):
        line = 0 if i == empty_row else fitter.lorfunc(f, 0, 1.5, 3563.0 + chi * g ** 2, 0.15)
        rows.append(-6 + line + 0.08 * RNG(seed + i).standard_normal(f.size))
    return f, np.asarray(gains, float), np.asarray(rows)


def test_stark_rows_known_truth():
    r = fit_stark_rows(*stark_map())
    assert r["ok"], r["reason"]
    assert abs(r["shift_max"] - (-3e-8 * 1720 ** 2)) < 3 * r["shift_max_err"]
    assert np.allclose(r["f0"], 3563.0 - 3e-8 * np.array([0, 430, 860, 1290, 1720.0]) ** 2, atol=0.01)


def test_stark_rows_one_empty_row():
    r = fit_stark_rows(*stark_map(empty_row=2))
    assert not r["ok"] and "1 of 5 rows" in r["reason"] and "gain 860" in r["reason"], r["reason"]
    assert r["rows_trusted"] == 4


def test_dephasing_contrast_step_at_the_first_gain():
    """A loss of 40 % contrast at any non-zero gain (not a Gaussian law in gain: e.g. a tone that excites the qubit)
    shows as ln C0 = ln 0.6 in the fit; the rule refuses k then."""
    from fitting.readout_efficiency import assess_dephasing, fit_dephasing
    d = dephasing_data(np.linspace(0, 48, 13))
    ref = dephasing_data(np.linspace(0, 48, 13), amp=3.0)
    mid = ref["avgi"].mean(axis=1, keepdims=True), ref["avgq"].mean(axis=1, keepdims=True)
    d["avgi"][1:] = mid[0][1:] + 0.6 * (ref["avgi"][1:] - mid[0][1:])
    d["avgq"][1:] = mid[1][1:] + 0.6 * (ref["avgq"][1:] - mid[1][1:])
    r = assess_dephasing(d["gains"], fit_dephasing(d))
    assert not r["ok"] and "ln C0" in r["reason"], r["reason"]
