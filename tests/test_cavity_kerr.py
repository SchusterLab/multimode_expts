"""M1 Kerr from a displacement cavity Ramsey gain sweep: model (theory.cavity_kerr) and estimator (fitting.cavity_kerr).

The real-data pins use tests/data/cavity_kerr/cavity_ramsey_runs.json (labdev runs copied by tools/kerr_fixture.py);
nothing here reads the network.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import curve_fit

from fitting.cavity_kerr import assess_kerr_ramsey, ramsey_trace_model
from theory.cavity_kerr import kerr_ramsey_p0, kerr_ramsey_p0_dephased, poisson_cutoff, rigid_ramsey_p0

FIXTURE = Path(__file__).parent / "data" / "cavity_kerr" / "cavity_ramsey_runs.json"
T = 0.05 + 0.04 * np.arange(125)                  # us, as the device runs
GAINS = (224, 373, 522, 671, 820, 969)            # DAC units, as the device runs
G2A = 0.0013423                                   # |alpha| per gain unit at 0.15 mA
RF = 1.0                                          # MHz


# ---- model --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("a2", [0.0, 0.05, 0.4, 1.7, 6.0])
@pytest.mark.parametrize("phi0", [0.0, 0.3, np.pi])
def test_zero_kerr_is_the_rigid_coherent_state(a2, phi0):
    det = -0.987
    np.testing.assert_allclose(kerr_ramsey_p0(T, a2, det, 0.0, phi0), rigid_ramsey_p0(T, a2, det, phi0),
                               rtol=1e-9, atol=1e-12)


def test_small_kerr_times_window_approaches_the_rigid_form():
    a2, det = 1.0, -0.99
    gap = [np.max(np.abs(kerr_ramsey_p0(T, a2, det, k) - rigid_ramsey_p0(T, a2, det))) for k in (1e-3, 1e-4, 1e-5)]
    assert gap[0] > gap[1] > gap[2] and gap[2] < 1e-3


@pytest.mark.parametrize("a2", [0.1, 1.0, 3.0])
def test_value_at_zero_wait(a2):
    # phi0 = pi: the second pulse undoes the first; phi0 = 0: it doubles the displacement
    assert kerr_ramsey_p0(0.0, a2, -1.0, -0.05, np.pi) == pytest.approx(1.0, abs=1e-12)
    assert kerr_ramsey_p0(0.0, a2, -1.0, -0.05, 0.0) == pytest.approx(np.exp(-4 * a2), rel=1e-9)


@pytest.mark.parametrize("a2", [0.01, 0.8, 4.0, 25.0])
def test_fock_cutoff_converges(a2):
    n = poisson_cutoff(a2)
    p = kerr_ramsey_p0(T, a2, -0.98, -0.05, 0.7)
    np.testing.assert_allclose(p, kerr_ramsey_p0(T, a2, -0.98, -0.05, 0.7, n_max=n + 30), atol=1e-10)
    assert np.max(np.abs(p - kerr_ramsey_p0(T, a2, -0.98, -0.05, 0.7, n_max=max(n // 2, 1)))) > 1e-8 or a2 < 0.05


def test_probability_bounds_and_dephased_average():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a2, det, k, ph = rng.uniform(0, 5), rng.uniform(-1.5, -0.5), rng.uniform(-0.2, 0.2), rng.uniform(0, 6.3)
        p = kerr_ramsey_p0(T, a2, det, k, ph)
        assert np.all(p >= 0) and np.all(p <= 1 + 1e-12)
    for a2 in (0.2, 1.5):      # all Fock phases random = the cos average of the rigid form = e^{-2a2} I0(2a2)
        assert kerr_ramsey_p0_dephased(a2) == pytest.approx(np.exp(-2 * a2) * np.i0(2 * a2), rel=1e-10)


def test_phi0_array_matches_scalar_calls():
    ph = np.array([0.0, 1.0, 2.5])
    m = kerr_ramsey_p0(T, 0.9, -1.01, -0.03, ph)
    assert m.shape == (T.size, 3)
    for j, p in enumerate(ph):
        np.testing.assert_allclose(m[:, j], kerr_ramsey_p0(T, 0.9, -1.01, -0.03, p), atol=1e-14)


# ---- synthetic data -----------------------------------------------------------------------------------------------
def synthetic(kerr_khz, scale, seed, *, gains=GAINS, noise=0.22, detuning_khz=1.0, phi0=0.3, tau_us=150.0,
              sign_check=True, g2a=G2A, e=None):
    """A gain sweep like the device sets: drive at fref, plus one trace at fref + 0.1 MHz (sign check).
    e: dict(chi_khz, chi_prime_khz, phi0, tau_us) adds the same gains with the qubit in e (5-element traces, contrast
    of the other sign as on the device: the slow pi then maps the vacuum to g)."""
    rng = np.random.default_rng(seed)
    fref = 4992.559
    spec = [(g, fref, "g") for g in gains] + ([(373, fref + 0.1, "g")] if sign_check else [])
    spec += [(g, fref, "e") for g in gains] if e else []
    traces = []
    for g, fd, st in spec:
        D = detuning_khz / 1e3 - (fd - fref)
        K, ph, tau, sgn = kerr_khz / 1e3, phi0, tau_us, 1
        if st == "e":
            D, K, ph, tau, sgn = D + e["chi_khz"] / 1e3, K + e["chi_prime_khz"] / 1e3, e["phi0"], e["tau_us"], -1
        M = ramsey_trace_model(T, (scale * g * g2a) ** 2, D - RF, K, ph, 1 / tau)
        c, A = rng.uniform(-5, -3), sgn * rng.uniform(5, 7)
        y = c + A * M + noise * rng.standard_normal(T.size)
        traces.append((T, y, g, fd, st) if e else (T, y, g, fd))
    return traces


@pytest.mark.parametrize("kerr_khz,scale", [(-50.0, 1.0), (-2.0, 0.9), (10.0, 1.1)])
def test_synthetic_truth_is_recovered(kerr_khz, scale):
    r = assess_kerr_ramsey(synthetic(kerr_khz, scale, seed=7), RF, G2A)
    assert r["ok"], r.get("reason")
    assert abs(r["kerr_khz"] - kerr_khz) < 3 * r["kerr_khz_err"]
    assert abs(r["alpha_scale"] - scale) < 3 * r["alpha_scale_err"]
    assert abs(r["detuning_khz"] - 1.0) < 3 * r["detuning_khz_err"]
    assert 0.5 < r["chi2_red"] < 2


def test_kerr_error_bars_are_calibrated():
    """Pull (K_fit - K_true) / K_err over 20 noise seeds: mean ~0, spread ~1 (about a 3 sigma band for 20 samples)."""
    pulls = []
    for seed in range(20):
        r = assess_kerr_ramsey(synthetic(-20.0, 1.0, seed=100 + seed), RF, G2A)
        assert r["ok"], r.get("reason")
        pulls.append((r["kerr_khz"] + 20.0) / r["kerr_khz_err"])
    pulls = np.asarray(pulls)
    assert abs(pulls.mean()) < 3 / np.sqrt(pulls.size)
    assert 0.5 < pulls.std(ddof=1) < 1.5


def _rigid_blob_frequency(t, y, f0, a2):
    """The old method, per trace: c + a exp(-b (1 - cos(2 pi f t + phi))) e^{-t/tau}; returns f (MHz)."""
    def m(t, c, a, b, f, phi, tau):
        return c + a * np.exp(-b * (1 - np.cos(2 * np.pi * f * t + phi))) * np.exp(-t / tau)
    best = None
    for phi in np.arange(6) * np.pi / 3:
        try:
            p, _ = curve_fit(m, t, y, p0=[y.min(), np.ptp(y), 2 * a2, f0, phi, 100.0], maxfev=20000)
        except RuntimeError:
            continue
        cost = np.sum((m(t, *p) - y) ** 2)
        if best is None or cost < best[0]:
            best = (cost, p[3])
    return abs(best[1])


def test_old_rigid_blob_method_gives_about_half_the_kerr():
    """Exact-model data at K = -50 kHz, |alpha|^2 0.07-1.4, window 5 us. Per-trace rigid fits and a line of f against
    |alpha|^2 give |K| ~ 0.5 x true: the n = 0 <-> 1 beat has no Kerr shift. The global fit gets K on the same data."""
    a2 = np.linspace(0.07, 1.4, 6)
    gains = np.sqrt(a2) / G2A
    traces = synthetic(-50.0, 1.0, seed=3, gains=gains, noise=0.02, tau_us=1e6, sign_check=False)
    f = [_rigid_blob_frequency(t, y, RF - 0.001, x) for (t, y, _, _), x in zip(traces, a2)]
    k_old = -np.polyfit(a2, f, 1)[0] * 1e3            # f_osc = rf - D - K |alpha|^2 in the rigid picture
    assert 0.3 < k_old / -50.0 < 0.75, k_old
    r = assess_kerr_ramsey(traces, RF, G2A)
    assert r["ok"] and abs(r["kerr_khz"] + 50.0) < 0.5


E_TRUTH = dict(chi_khz=-180.0, chi_prime_khz=-12.0, phi0=1.1, tau_us=40.0)


def test_e_traces_give_chi_and_chi_prime():
    """g and e traces of one sweep: K, chi = D_e - D and chi' = K_e - K come back within 3 sigma; the g-only
    numbers stay those of the g traces alone within their errors."""
    tr = synthetic(-20.0, 1.0, seed=11, e=E_TRUTH)
    r = assess_kerr_ramsey(tr, RF, G2A)
    assert r["ok"], r.get("reason")
    assert r["n_traces_e"] == len(GAINS) and r["n_traces"] == len(tr)
    assert abs(r["kerr_khz"] + 20.0) < 3 * r["kerr_khz_err"]
    assert abs(r["chi_khz"] - E_TRUTH["chi_khz"]) < 3 * r["chi_khz_err"]
    assert abs(r["chi_prime_khz"] - E_TRUTH["chi_prime_khz"]) < 3 * r["chi_prime_khz_err"]
    assert abs(r["kerr_e_khz"] - (-20.0 + E_TRUTH["chi_prime_khz"])) < 3 * r["kerr_e_khz_err"]
    assert abs(r["detuning_e_khz"] - (1.0 + E_TRUTH["chi_khz"])) < 3 * r["detuning_e_khz_err"]
    assert 0.5 < r["chi2_red"] < 2
    assert list(r["_per_trace"]["state"]).count("e") == len(GAINS)
    g_only = assess_kerr_ramsey([t[:4] for t in tr if t[4] == "g"], RF, G2A)
    assert np.isnan(g_only["chi_khz"]) and g_only["n_traces_e"] == 0
    assert abs(g_only["kerr_khz"] - r["kerr_khz"]) < 2 * g_only["kerr_khz_err"]


def test_e_traces_need_two_gains_and_a_known_state():
    tr = synthetic(-20.0, 1.0, seed=12, e=E_TRUTH, sign_check=False)
    one_e = [t for t in tr if t[4] == "g"] + [next(t for t in tr if t[4] == "e")]
    assert _bad(assess_kerr_ramsey(one_e, RF, G2A))
    assert _bad(assess_kerr_ramsey([t for t in tr if t[4] == "e"], RF, G2A))          # no g traces
    assert _bad(assess_kerr_ramsey([t[:4] + ("f",) for t in tr], RF, G2A))


# ---- failures: ok=False with a reason, never an exception -----------------------------------------------------------
def _bad(r):
    return r["ok"] is False and isinstance(r.get("reason"), str) and r["reason"]


def test_no_traces_or_not_a_list():
    assert _bad(assess_kerr_ramsey([], RF, G2A))
    assert _bad(assess_kerr_ramsey(None, RF, G2A))
    assert _bad(assess_kerr_ramsey([(T, T, 300)], RF, G2A))


def test_one_trace_or_one_gain():
    tr = synthetic(-50.0, 1.0, seed=1, sign_check=False)
    assert _bad(assess_kerr_ramsey(tr[:1], RF, G2A))
    assert _bad(assess_kerr_ramsey([tr[2], (tr[3][0], tr[3][1], tr[2][2], tr[3][3])], RF, G2A))


def test_nan_and_mismatched_lengths():
    tr = synthetic(-50.0, 1.0, seed=1)
    y = tr[0][1].copy()
    y[5] = np.nan
    assert _bad(assess_kerr_ramsey([(T, y, 224, 4992.559)] + tr[1:], RF, G2A))
    assert _bad(assess_kerr_ramsey([(T, tr[0][1][:-1], 224, 4992.559)] + tr[1:], RF, G2A))
    assert _bad(assess_kerr_ramsey(tr, float("nan"), G2A))
    assert _bad(assess_kerr_ramsey(tr, RF, -1.0))


def test_noise_only_has_no_fringe():
    rng = np.random.default_rng(5)
    tr = [(T, -2 + 0.22 * rng.standard_normal(T.size), g, 4992.559) for g in GAINS]
    assert _bad(assess_kerr_ramsey(tr, RF, G2A))


def test_alpha_too_small_to_see_kerr():
    """|alpha|^2 <= 0.05: a clear fringe (SNR ~ 10), but K enters only through the weak n = 2 terms, so it is not
    resolved (or a second K fits as well)."""
    gains = np.sqrt(np.linspace(0.01, 0.05, 5)) / G2A
    r = assess_kerr_ramsey(synthetic(-50.0, 1.0, seed=2, gains=gains, noise=0.05, sign_check=False), RF, G2A)
    assert _bad(r) and r["snr"] > 5 and r["reason"].startswith("K ")


# ---- real data (fixture) ------------------------------------------------------------------------------------------
def _real(name):
    s = json.loads(FIXTURE.read_text())["sets"][name]
    return [(np.array(x["t_us"]), np.array(x["y"]), x["gain"], x["drive_mhz"]) for x in s["traces"]], s


# The numbers of the scratch kerrfit.py (2026-12-12/13): std(y) weights, one phi0, and these traces. The 0.45 and 0.40
# mA numbers left out one sign-check trace each (c8rt6, c4ryg); found by refitting, the note does not say so.
# gain_to_alpha is the config value in the runs (0.0013423 for 0.15 and 0.45 mA, 0.00122498 for 0.40 mA).
REFERENCE = {   # set: (left out, K kHz, K_err, alpha scale, its err)
    "0.15mA": ((), -50.6, 0.6, 0.996, 0.005),
    "0.45mA": (("c8rt6",), -1.7, 0.5, 0.898, 0.009),
    "0.40mA": (("c4ryg",), -3.92, 0.49, 1.001, 0.009),
}
# This estimator with its defaults (noise weights, a phase per drive frequency) on all traces of each set.
DEFAULT = {     # set: (K kHz, K_err, alpha scale, its err)
    "0.15mA": (-50.81, 0.49, 0.9981, 0.0045),
    "0.45mA": (-2.52, 0.37, 0.8966, 0.0055),
    "0.40mA": (-3.54, 0.37, 0.9991, 0.0059),
}


@pytest.mark.parametrize("name", list(REFERENCE))
def test_real_data_reproduces_the_reference_fit(name):
    """Same model options and traces as the scratch fit: K, its error and s agree to 0.1 of the quoted error (the
    quoted values are rounded; the ~0.4 % difference in the dephased term and the optimiser stay far below that)."""
    left_out, k, k_err, s, s_err = REFERENCE[name]
    traces, st = _real(name)
    keep = [tr for tr, x in zip(traces, st["traces"]) if x["code"] not in left_out]
    r = assess_kerr_ramsey(keep, st["rf_mhz"], st["gain_to_alpha"], weights="std", phase_per_drive=False)
    assert r["ok"], r.get("reason")
    assert abs(r["kerr_khz"] - k) <= 0.1 * k_err
    assert abs(r["kerr_khz_err"] - k_err) <= 0.1 * k_err
    assert abs(r["alpha_scale"] - s) <= 0.002


@pytest.mark.parametrize("name", list(DEFAULT))
def test_real_data_default_fit(name):
    """All traces, default options: pinned to 0.1 of its own error (regression), ok, chi2_red ~ 1, and within 2 sigma
    of the reference K (the 0.45 mA set moves most, -1.7 -> -2.5 kHz: the reference left out c8rt6 and had no
    phase offset for the moved drive)."""
    k, k_err, s, s_err = DEFAULT[name]
    traces, st = _real(name)
    r = assess_kerr_ramsey(traces, st["rf_mhz"], st["gain_to_alpha"])
    assert r["ok"], r.get("reason")
    assert r["n_traces"] == len(traces)
    assert abs(r["kerr_khz"] - k) <= 0.1 * k_err and abs(r["kerr_khz_err"] - k_err) <= 0.1 * k_err
    assert abs(r["alpha_scale"] - s) <= 0.2 * s_err
    assert 0.7 < r["chi2_red"] < 1.5 and r["snr"] > 15
    _, k_ref, k_ref_err, _, _ = REFERENCE[name]
    assert abs(r["kerr_khz"] - k_ref) < 2 * k_ref_err
