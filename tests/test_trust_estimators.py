"""Trust rules (fit + check, ``assess_<thing>`` in fitting/single_shot.py, rabi.py, ramsey.py, decay.py, spectroscopy.py): synthetic data with
a known truth (the estimate is right and ok), failure cases (no signal, feature at the edge, unresolved scale, ...:
not ok, with the reason of the check that failed), and the contract (never raises, flat dict, ok + reason).
The real-run pins are in tests/test_trust_replay.py; the Experiment wiring in tests/test_trust_experiments.py.
"""
import numpy as np
import pytest

from fitting.contract import result_scalars
from fitting.decay import assess_t1
from fitting.models import exp_decay, hanger as hanger_s21, lorentzian, parity_decay
from fitting.quality import noise_sigma, snr
from fitting.rabi import assess_amplitude_rabi, assess_length_rabi
from fitting.rabi import pi_hpi_from_phase
from fitting.models import cos_fringe as fringe
from fitting.ramsey import DISPLACEMENT_RAMSEY_TRUST, assess_phase_fringe
from fitting.ramsey import assess_ramsey
from fitting.single_shot import assess_single_shot, best_threshold
from fitting.spectroscopy import assess_lorentzian, assess_resonator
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
    (assess_amplitude_rabi, ([1, 2, 3], [1, 2, 3])),
    (assess_ramsey, (np.arange(20.0), np.zeros(20), 0.5)),
    (assess_t1, (np.arange(20.0), np.full(20, np.nan))),
    (assess_lorentzian, ("a", "b")),
    (assess_resonator, (np.arange(5.0), np.arange(6.0))),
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
    r = assess_amplitude_rabi(*rabi())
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
    r = assess_amplitude_rabi(*rabi(**kw))
    assert not r["ok"] and reason in r["reason"]


def test_rabi_noise_only():
    g = np.linspace(0, 24000, 61)
    r = assess_amplitude_rabi(g, RNG(3).standard_normal(61))
    assert not r["ok"]


# ------------------------------------------------------------------------------------------------------- Ramsey
def ramsey(f=0.53, rf=0.5, t2=8.0, n=201, step=0.05, amp=3.0, noise=0.15, seed=4):
    t = 0.02 + step * np.arange(n)
    y = -2 + amp * np.cos(2 * np.pi * f * t + 0.4) * np.exp(-t / t2) + noise * RNG(seed).standard_normal(n)
    return t, y, rf


def test_ramsey_known_truth_and_pull():
    pulls = []
    for seed in range(8):
        r = assess_ramsey(*ramsey(seed=seed))
        assert r["ok"], r["reason"]
        pulls.append((r["freq"] - 0.53) / r["freq_err"])
        assert r["f_adjust"] == pytest.approx(0.5 - 0.53, abs=5e-3)
    assert np.std(pulls) < 2.5 and abs(np.mean(pulls)) < 2.0


def test_ramsey_long_scan_many_fringes():
    """376 points at 8 us, fringe 0.032 MHz: 96 fringes in the scan. fitdecaysin capped f at 50 / scan before
    (2026-12-13), so the storage Ramsey runs of 12-12 did not fit; the cap is now the Nyquist frequency."""
    t = 8.0 * np.arange(376)
    y = -2 + 2 * np.cos(2 * np.pi * 0.032 * t) * np.exp(-t / 900) + 0.3 * RNG(5).standard_normal(t.size)
    r = assess_ramsey(t, y, 0.02)
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(0.032, rel=1e-3)


def test_decaysin_frequency_bound_is_the_nyquist_frequency():
    """Since 12-18 (stream J) the bound is the Nyquist frequency at any number of points: the old 50 / span below
    ~100 points let a fit take the alias above Nyquist (same residual)."""
    from fitting.oscillation import max_freq
    x = np.linspace(0, 10, 101)
    assert max_freq(x) == pytest.approx(5.0)
    x = np.linspace(0, 10, 41)
    assert max_freq(x) == pytest.approx(2.0)      # was 5.0 (50 / span) before 12-18
    x = np.linspace(0, 10, 401)
    assert max_freq(x) == pytest.approx(20.0)


@pytest.mark.parametrize("kw,reason", [
    (dict(f=0.3, rf=0.1), "outside"),                     # 3 x ramsey_freq: the detuning sign is ambiguous
    (dict(amp=0.05, noise=0.5), ""),                      # no fringe
    (dict(t2=0.06), ""),                                  # gone within two points
    (dict(f=0.04, rf=0.04, n=101, step=0.1, t2=200.0), "fringe periods"),   # 0.4 periods in 10 us: no turning point
])
def test_ramsey_failures(kw, reason):
    r = assess_ramsey(*ramsey(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


def test_ramsey_past_the_first_turning_point():
    """0.75 fringe periods with a slow decay (the ladder Ramsey scans of autocal): the turning point is in the scan,
    the frequency is resolved, the rule passes and finds the true frequency."""
    r = assess_ramsey(*ramsey(f=0.075, rf=0.1, n=101, step=0.1, t2=200.0))
    assert r["ok"], r["reason"]
    assert 0.5 < r["periods"] < 1 and abs(r["freq"] - 0.075) < 3 * r["freq_err"]


def test_ramsey_zero_detuning():
    t, y, _ = ramsey()
    r = assess_ramsey(t, y, 0.0)
    assert not r["ok"] and "ramsey_freq = 0" in r["reason"]


def test_displacement_ramsey_white_snr():
    """A large-|alpha| displacement Ramsey is a train of narrow peaks, not a sine: the residual of a sine fit is the
    harmonics. snr_noise='white' measures the fringe against the trace's white noise instead."""
    t = 0.05 + 0.04 * np.arange(125)
    p0 = rigid_ramsey_p0(t, 2.5, -1.0, 0.3)                     # fringe at 1 MHz, |alpha|^2 = 2.5
    y = -6 + 7 * p0 + 0.25 * RNG(6).standard_normal(t.size)
    plain = assess_ramsey(t, y, 1.0)
    white = assess_ramsey(t, y, 1.0, **DISPLACEMENT_RAMSEY_TRUST)
    assert white["ok"], white["reason"]
    assert white["snr_white"] > plain["snr"]
    assert white["freq"] == pytest.approx(1.0, abs=0.02)
    noise = assess_ramsey(t, -6 + 0.25 * RNG(7).standard_normal(t.size), 1.0, **DISPLACEMENT_RAMSEY_TRUST)
    assert not noise["ok"]


# ------------------------------------------------------------------------------------------------------- T1
def t1_trace(T=100.0, stop=500.0, n=51, model="exp", fock=1, noise=0.1, seed=8):
    t = np.linspace(0, stop, n)
    y = exp_decay(t, 2.0, -6.0, T) if model == "exp" else parity_decay(t, -1.0, 3.0, T, fock)
    return t, y + noise * RNG(seed).standard_normal(n)


@pytest.mark.parametrize("model,fock", [("exp", 1), ("parity", 1), ("parity", 2)])
def test_t1_known_truth(model, fock):
    r = assess_t1(*t1_trace(model=model, fock=fock), model=model, fock=fock)
    assert r["ok"], r["reason"]
    assert abs(r["T1"] - 100) < 4 * r["T1_err"] and r["T1_err"] < 10


@pytest.mark.parametrize("kw,reason", [
    (dict(T=8.0), "too short"),                            # under two steps of 10 us
    (dict(noise=4.0), ""),                                 # buried in noise
])
def test_t1_failures(kw, reason):
    r = assess_t1(*t1_trace(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


@pytest.mark.parametrize("seed", range(10))
def test_t1_unresolved_long_decay(seed):
    """True T1 10 x the scan: the trace is nearly a line, amp and T1 are degenerate. Either T1 runs out of the scan
    or its error is large; some noise draws gave T1 = 300 +- 135 us, which a 50 % error limit let through."""
    r = assess_t1(*t1_trace(T=5000.0, seed=seed))
    assert not r["ok"]


def test_t1_bad_model():
    assert "model" in assess_t1(*t1_trace(), model="gauss")["reason"]
    assert "fock" in assess_t1(*t1_trace(), model="parity", fock=3)["reason"]


# ------------------------------------------------------------------------------------------------------- spectroscopy
def line(f0=3563.0, w=0.2, height=1.5, lo=3553.0, hi=3573.0, n=201, noise=0.08, seed=9):
    f = np.linspace(lo, hi, n)
    return f, -6 + lorentzian(f, 0, height, f0, w) + noise * RNG(seed).standard_normal(n)


@pytest.mark.parametrize("height", [1.5, -1.5])
def test_lorentzian_known_truth(height):
    r = assess_lorentzian(*line(height=height))
    assert r["ok"], r["reason"]
    assert abs(r["f0"] - 3563.0) < 4 * r["f0_err"] and r["f0_err"] < 0.05
    assert r["width"] == pytest.approx(0.2, rel=0.15) and np.sign(r["height"]) == np.sign(height)


@pytest.mark.parametrize("kw,reason", [
    (dict(f0=3572.8), "edge"),
    (dict(height=0.05, noise=0.2), ""),
    (dict(w=6.0), "width"),
])
def test_lorentzian_failures(kw, reason):
    r = assess_lorentzian(*line(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


def test_lorentzian_one_point_spike():
    f, y = line(height=0.0)
    y[100] += 3.0                       # one glitch, no line
    r = assess_lorentzian(f, y)
    assert not r["ok"]


def hanger(f0=750.3, qi=5000.0, qe=1500.0, phi=0.6, lo=745.0, hi=757.0, n=101, noise=0.05, seed=10):
    f = np.linspace(lo, hi, n)
    y = hanger_s21(f, f0, qi, qe, phi, 4.0, 6.0, -0.15)
    return f, y + noise * RNG(seed).standard_normal(n)


def test_resonator_known_truth():
    r = assess_resonator(*hanger())
    assert r["ok"], r["reason"]
    assert r["f0"] == pytest.approx(750.3, abs=0.05)
    assert r["width"] == pytest.approx(750.3 * (1 / 5000 + 1 / 1500), rel=0.15)


def test_resonator_off_window():
    r = assess_resonator(*hanger(f0=744.0))
    assert not r["ok"]


def test_t1_beyond_three_scans_even_when_precise():
    """Low noise: T1 = 6 x the scan is fitted with a small error, but the scan does not cover it (the extrapolated
    T1 depends on the model being exactly exponential); only the 3 x scan limit refuses it."""
    r = assess_t1(*t1_trace(T=3000.0, noise=0.002))
    assert r["T1_err"] < 0.25 * r["T1"]
    assert not r["ok"] and "not resolved" in r["reason"], r["reason"]


def test_resonator_half_line_in_the_scan():
    """An asymmetric hanger (Fano: dip, then peak 0.67 MHz higher) whose peak lies in the last 5 % of the scan.
    The fit puts f0 between dip and peak, inside the trusted window, so the centre test alone passes; but the
    line is not covered (12-11 run cx2tv). The model-extremum test refuses it."""
    full = assess_resonator(*hanger(phi=-0.9, noise=0.03))
    assert full["ok"], full["reason"]
    assert full["_extrema"] == pytest.approx([750.06, 750.73], abs=0.02)
    r = assess_resonator(*hanger(phi=-0.9, lo=745.0, hi=750.9, n=60, noise=0.03))
    assert r["f0"] == pytest.approx(750.3, abs=0.05) and r["f0"] < r["hi"] - 0.05 * (r["hi"] - r["lo"])
    assert not r["ok"] and "part of the line is outside the scan" in r["reason"], r["reason"]


def test_line_features_fit_off_the_feature():
    """The data's largest feature must be at a model extremum: a model line 5 MHz away from the data's peak fails."""
    from fitting.spectroscopy import _feature_checks, line_features
    f, y = line()
    ext, dev, f_data = line_features(f[1:-1], y[1:-1], lambda u: lorentzian(u, -6, 1.5, 3568.0, 0.2), 0.4)
    assert f_data == pytest.approx(3563.0, abs=0.1) and ext == pytest.approx([3568.0], abs=0.01)
    checks = _feature_checks(ext, f_data, 0.4, f[1], f[-2], f[1] - f[0], 0.05)
    assert [c[0] for c in checks] == [True, True, False]
    assert checks[2][2] == "noise"                 # the reason code: a fit off the feature is a fit to noise
    ext, dev, f_data = line_features(f[1:-1], y[1:-1], lambda u: lorentzian(u, -6, 1.5, 3563.0, 0.2), 0.4)
    assert all(c[0] for c in _feature_checks(ext, f_data, 0.4, f[1], f[-2], f[1] - f[0], 0.05))


def test_lorentzian_single_outlier_does_not_take_the_fit():
    """One glitch point twice as tall as the line, 6 MHz away (12-12/13 storage spectra cty3y.2, cgr6j): the start
    at the 3-point running median finds the real line, and the fit with the lowest residual wins."""
    f, y = line(w=0.4)
    y = y.copy()
    y[np.argmin(np.abs(f - 3569.0))] -= 3.0
    r = assess_lorentzian(f, y)
    assert r["ok"], r["reason"]
    assert r["f0"] == pytest.approx(3563.0, abs=0.05)


def test_lorentzian_line_two_points_wide():
    """A deep line about two scan points wide next to a broad shallow dip (12-13 storage spectrum c9ced): the data
    feature is the deep line (3-point running mean; a running median would remove it), the fit sits on it."""
    f = np.linspace(870.0, 890.0, 251)                       # step 0.08 MHz; line on the point 878.96
    y = (-0.3 + lorentzian(f, 0, -3.0, 878.96, 0.045) + lorentzian(f, 0, -1.2, 878.2, 0.3)
         + 0.1 * RNG(3).standard_normal(f.size))
    r = assess_lorentzian(f, y)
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
        r = assess_length_rabi(*length_rabi(seed=seed))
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
    r = assess_length_rabi(*length_rabi(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


def test_length_rabi_depth_against_readout_levels():
    """A full swap (amp 3, depth 6) between levels 7 apart is ok (depth 0.86); the same clean oscillation at half the
    amplitude (a detuned swap, cr9wd / c8bht) is not; without levels the depth is not checked."""
    levels = (-6.0, 1.0)
    full = assess_length_rabi(*length_rabi(), levels=levels)
    assert full["ok"] and full["depth"] == pytest.approx(6 / 7, abs=0.02), full["reason"]
    half = assess_length_rabi(*length_rabi(amp=1.5), levels=levels)
    assert not half["ok"] and "swap too shallow" in half["reason"] and half["depth"] == pytest.approx(3 / 7, abs=0.02)
    assert assess_length_rabi(*length_rabi(amp=1.5))["ok"]
    assert np.isnan(assess_length_rabi(*length_rabi(amp=1.5))["depth"])


# ---- Ramsey phase fringe (CavityModeRamsey sweep='phase') ----------------------------------------------------------
def phase_fringe(n=12, amp=2.0, phase0=72.0, noise=0.2, span=360.0, seed=21):
    ph = span / n * np.arange(n)
    return ph, fringe(ph, -4.0, amp, phase0) + noise * RNG(seed).standard_normal(n)


def test_phase_fringe_known_truth_and_pull():
    pulls = []
    for seed in range(20):
        r = assess_phase_fringe(*phase_fringe(seed=seed))
        assert r["ok"], r["reason"]
        pulls.append(((r["phase0_deg"] - 72.0 + 180) % 360 - 180) / r["phase0_deg_err"])
    assert abs(r["amp"] - 2.0) < 4 * r["amp_err"]
    assert 0.5 < np.std(pulls) < 2.0


@pytest.mark.parametrize("kw,reason", [
    (dict(amp=0.1), "no resolved fringe"),                      # coherence gone: phase0 is noise
    (dict(n=12, span=180.0), "gap"),                            # half the circle: 195 deg gap
    (dict(n=5), "phases, need"),
])
def test_phase_fringe_failures(kw, reason):
    r = assess_phase_fringe(*phase_fringe(**kw))
    assert not r["ok"] and reason in r["reason"], r["reason"]


# ---- unresolved line (narrower than the scan step; round 3, guan: the centre decides) --------------------------------
def narrow_line(glitch=False, seed=61):
    """Storage-spectrum-like scan, step 0.08 MHz, noise 0.2. glitch=False: a line of half width 0.03 MHz (unresolved)
    between two grid points, so 2 points dip (as c4cxy / cmfj3: 3 points at 9-19 sigma). glitch=True: one point only,
    -4 deep, neighbours untouched (a one-point outlier)."""
    f = np.linspace(1220.0, 1252.0, 401)
    y = 0.4 + 0.2 * RNG(seed).standard_normal(f.size)
    if glitch:
        y[200] -= 4.0
    else:
        y = y + lorentzian(f, 0, -6.0, 0.5 * (f[200] + f[201]), 0.03)
    return f, y


def test_unresolved_line_is_ok_with_width_bound():
    f, y = narrow_line()
    r = assess_lorentzian(f, y)
    assert r["ok"], r["reason"]
    assert r["width_resolved"] is False and r["width"] == pytest.approx(0.04) and r["width_fit"] < 0.04
    assert "width not resolved" in r["note"] and r["line_points"] >= 2
    assert abs(r["f0"] - 0.5 * (f[200] + f[201])) < 0.04


def test_one_point_glitch_is_not_an_unresolved_line():
    """cv4th / c5and: one point, the fit takes it for a line narrower than the step. One point cannot be told from
    a glitch, however deep; the rule asks for 2 points beyond 3 sigma of the white noise."""
    r = assess_lorentzian(*narrow_line(glitch=True))
    assert not r["ok"] and "cannot be told from a glitch" in r["reason"], r["reason"]
    assert r["line_points"] == 1


def test_resolved_line_keeps_its_width():
    r = assess_lorentzian(*line())
    assert r["ok"] and r["width_resolved"] is True and r["width"] == pytest.approx(r["width_fit"])


def test_unresolved_line_needs_a_centre_within_half_a_step():
    from fitting.spectroscopy import _line_checks
    kw = dict(min_snr=5.0, margin=0.05, min_width_steps=0.5, max_width_frac=0.25, points=3)
    good, resolved = _line_checks(1236.13, 0.01, 0.03, 18.0, 1220.0, 1252.0, 0.08, **kw)
    assert good == "" and resolved is False
    bad, _ = _line_checks(1236.13, 0.05, 0.03, 18.0, 1220.0, 1252.0, 0.08, **kw)
    assert "centre error" in bad and "half a step" in bad
