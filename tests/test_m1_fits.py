"""The M1 estimators on the fitting contract (docs/labdev/fitting-contract.md): chevron, N = 1 map, parity revival,
vacuum width (gain to alpha), Ramsey shift, phase fringe, the ef T1 with two exponentials, the Kerr check.

Known truth on synthetic data (values and the pull spread of the errors over noise seeds), the failure cases with
their reasons, never raising on bad data, and real-run pins from stored bf5 autocal runs
(tests/data/m1_fits/runs.json, tools/m1_fixture.py, labdev read only) with autocal's decisions through the adapters
of experiments/autocal/_checks.py.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from fitting.chevron import AUTOCAL_LADDER, AUTOCAL_STORAGE, assess_chevron, check_chevron, fit_chevron
from fitting.decay import check_t1, fit_t1, fit_t1_ef
from fitting.error_amplification import N1_AUTOCAL, check_n1_map, ea_success, fit_n1_map
from fitting.models import cos_fringe, exp_decay2, gaussian, vacuum_parity
from fitting.parity import (
    VACUUM_AUTOCAL,
    assess_vacuum_width,
    check_vacuum_width,
    fit_parity_revival,
    fit_vacuum_width,
)
from fitting.ramsey import AUTOCAL as RAMSEY_AUTOCAL
from fitting.ramsey import check_ramsey, fit_phase_fringe, fit_ramsey, ramsey_shift
from fitting.rabi import check_rabi
from fitting.spectroscopy import AUTOCAL as SPEC_AUTOCAL
from fitting.spectroscopy import check_line, fit_lorentzian

RNG = np.random.default_rng
SEEDS = range(40)
FIXTURE = Path(__file__).parent / "data" / "m1_fits" / "runs.json"
RUNS = {r["code"]: r for r in json.loads(FIXTURE.read_text())["runs"]}


def within(new, old, max_abs=None, max_rel=None):
    """The step's jump limit: the change from the old value is within max_abs or max_rel of it."""
    d = float(new) - float(old)
    return (max_abs is None or abs(d) <= max_abs) and (max_rel is None or old == 0 or abs(d / float(old)) <= max_rel)


def assert_calibrated(pulls, lo=0.65, hi=1.4):
    """40 seeds: the std of the pulls has a standard error of about 0.11, the mean about 0.16."""
    p = np.asarray(pulls, float)
    assert np.all(np.isfinite(p))
    m, s = float(np.mean(p)), float(np.std(p))
    assert lo < s < hi and abs(m) < 0.6, (m, s)


def arrays(code):
    return {k: np.asarray(v, float) for k, v in RUNS[code]["arrays"].items()}


def principal(z):
    """The signal along the principal axis of an IQ trace (as mmlab.qubit.signal)."""
    zc = z - z.mean()
    w = np.linalg.eigh(np.cov(np.stack([zc.real, zc.imag])))[1][:, -1]
    return zc.real * w[0] + zc.imag * w[1] + (z.mean() * (w[0] - 1j * w[1])).real


# ------------------------------------------------------------------------------------------------------- chevron
def chevron(f0, rabi, freqs, t, noise=0.15, high=1.5, low=-5.5, tau=8.0, seed=3):
    """A swap from the photon-in-M1 level (high) with the generalised Rabi form: P = rabi^2 / W^2 sin^2(pi W t),
    W = sqrt(rabi^2 + (f - f0)^2) (cyclic MHz)."""
    rng = RNG(seed)
    z = []
    for f in freqs:
        w = np.sqrt(rabi ** 2 + (f - f0) ** 2)
        p = (rabi / w) ** 2 * np.sin(np.pi * w * t) ** 2 * np.exp(-t / tau)
        z.append(high + (low - high) * p + rng.normal(0, noise, t.size))
    return np.array(z)


LADDER_T = 2.0 + 0.1 * np.arange(25)               # the ladder chevron: lengths 2.0 .. 4.4 us, 11 rows 0.5 MHz apart


def test_chevron_truth_and_pull():
    freqs = np.linspace(1984.8, 1989.8, 11)
    pulls = []
    for s in SEEDS:
        r = fit_chevron(freqs, LADDER_T, chevron(1986.10, 0.99, freqs, LADDER_T, seed=s))
        assert r["ok"], r["reason"]
        assert check_chevron(r, min_rows=3) == "", check_chevron(r, min_rows=3)
        pulls.append((r["f0"] - 1986.10) / r["f0_err"])
        assert r["pi_length"] == pytest.approx(1 / (2 * 0.99), rel=0.05)
    assert_calibrated(pulls)
    # the old rule (the row of largest contrast) is quantised to the 0.5 MHz grid
    assert r["best_contrast_freq"] in freqs


def test_chevron_storage_window_and_its_checks():
    t = 0.02 + 0.1 * np.arange(50)
    freqs = np.linspace(878.5, 879.7, 11)
    r = assess_chevron(freqs, t, chevron(879.12, 1 / (2 * 1.15), freqs, t, noise=0.05), **AUTOCAL_STORAGE)
    assert r["ok"] and r["f0"] == pytest.approx(879.12, abs=0.02) and r["pi_length"] == pytest.approx(1.15, rel=0.1)
    edge = fit_chevron(freqs, t, chevron(879.75, 1 / 2.4, freqs, t, noise=0.05))
    assert "edge" in check_chevron(edge, **AUTOCAL_STORAGE)
    inv = fit_chevron(freqs, t, chevron(879.1, 1 / 2.4, freqs, t, noise=0.05, high=-5.5, low=1.5))
    assert "photon-in-M1" in check_chevron(inv, **AUTOCAL_STORAGE)
    assert check_chevron(inv, **dict(AUTOCAL_STORAGE, start_high=False)) == ""
    flat = fit_chevron(freqs, t, 1.5 + RNG(0).normal(0, 0.05, (11, t.size)))
    assert not flat["ok"] or "low signal-to-noise" in check_chevron(flat, **AUTOCAL_STORAGE)


def test_chevron_slow_drift_rows_do_not_count():
    """A row of noise with a slow drift fits as a slow sine of large 'contrast' (0.40 mA f2-g3 c2e3v.12): a row
    needs one period in the scan to count."""
    freqs = np.linspace(1995.8, 2000.8, 11)
    z = chevron(1996.3, 1.6, freqs, LADDER_T, noise=0.3)
    z[6:] += np.linspace(-3, 3, LADDER_T.size)          # far rows: a drift larger than the swap
    r = fit_chevron(freqs, LADDER_T, z)
    assert r["ok"] and abs(r["f0"] - 1996.3) < 0.1 and not r["_rows"]["used"][6:].any()


# ------------------------------------------------------------------------------------------------------ N = 1 map
def n1_rows(centres, x, noise=0.03, seed=1, height=0.8, sigma=0.25):
    rng = RNG(seed)
    return np.array([gaussian(x, 0.1, height, c, sigma) + rng.normal(0, noise, x.size) for c in centres])


def test_n1_map_truth_and_reasons():
    x = np.linspace(1985.5, 1986.7, 49)
    r = fit_n1_map(x, n1_rows([1986.10, 1986.11, 1986.12, 1986.11, 1986.13], x))
    assert r["ok"] and r["rows_fit"] == 5 and r["center"] == pytest.approx(1986.11, abs=0.005)
    assert r["spread"] < 0.02 and check_n1_map(r) == ""
    spread = fit_n1_map(x, n1_rows([1985.9, 1986.0, 1986.1, 1986.2, 1986.3], x))
    assert "rows disagree" in check_n1_map(spread)
    weak = fit_n1_map(x, n1_rows([1986.1] * 5, x, height=0.1))          # below the 0.15 height of a counted row
    assert not weak["ok"] and "no row" in weak["reason"]
    two = fit_n1_map(x, np.vstack([n1_rows([1986.1, 1986.12], x), n1_rows([1986.1] * 3, x, height=0.1)]))
    assert two["rows_fit"] == 2 and "only 2 of 5" in check_n1_map(two)


def test_ea_success_odd_moves_even_returns():
    avgi = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])         # N = 1, 2; levels Ig 0, Ie 1; start in e
    s = ea_success(avgi, (0.0, 1.0), [1, 2], start_e=True)
    assert s[0, 0].tolist() == [0.0, 1.0] and s[1, 0].tolist() == [0.0, 1.0]


# ------------------------------------------------------------------------------------------------- parity revival
def test_parity_revival_truth_and_pull():
    t = 0.01 + 0.02 * np.arange(200)
    chi = 0.30                                          # revival at 1 / (2 chi) = 1.667 us
    pulls = []
    for s in SEEDS:
        y = 20 + 80 * np.cos(2 * np.pi * chi * t) * np.exp(-t / 30) + 6 * RNG(s).standard_normal(t.size)
        r = fit_parity_revival(t, y, start=dict(amp=100, freq=0.1, phase_deg=0))
        assert r["ok"], r["reason"]
        pulls.append((r["revival_time"] - 1 / (2 * chi)) / r["revival_time_err"])
        assert r["chi"] == pytest.approx(chi, abs=4 * r["chi_err"]) and r["pi_length"] == r["revival_time"]
    assert_calibrated(pulls)


# --------------------------------------------------------------------------------------------------- vacuum width
G2A_X = 112.0 * np.arange(41)                           # autocal's grid: gains 0 .. 4480


def test_vacuum_width_truth_pull_and_checks():
    pulls = []
    for s in SEEDS:
        y = vacuum_parity(G2A_X, 0.0, 0.95, 1.25e-3) + 0.016 * RNG(s).standard_normal(G2A_X.size)
        r = fit_vacuum_width(G2A_X, y, g2a_start=1.2e-3)
        assert r["ok"] and r["offset"] == 0.0
        pulls.append((r["gain_to_alpha"] - 1.25e-3) / r["gain_to_alpha_err"])
        assert abs(r["offset_free"]) < 4 * r["offset_free_err"]
    assert_calibrated(pulls)
    assert check_vacuum_width(r) == ""
    # an offset of the parity (a wrong confusion matrix) shows in the free fit
    off = fit_vacuum_width(G2A_X, vacuum_parity(G2A_X, 0.08, 0.95, 1.25e-3) + 0.005 * RNG(1).standard_normal(41))
    assert off["offset_free"] == pytest.approx(0.08, abs=0.01)
    assert "offset of the free fit" in check_vacuum_width(off, max_rel_err=1.0)
    low = assess_vacuum_width(G2A_X, vacuum_parity(G2A_X, 0.0, 0.7, 1.25e-3) + 0.005 * RNG(2).standard_normal(41))
    assert not low["ok"] and "contrast" in low["reason"]
    noisy = assess_vacuum_width(G2A_X, vacuum_parity(G2A_X, 0.0, 0.95, 1.25e-3) + 0.08 * RNG(3).standard_normal(41))
    assert not noisy["ok"] and "g2a fit error" in noisy["reason"]
    # no start value: the half width of the data
    assert fit_vacuum_width(G2A_X, y)["gain_to_alpha"] == pytest.approx(r["gain_to_alpha"], rel=1e-6)


# ------------------------------------------------------------------------------------- Ramsey shift, phase fringe
def test_ramsey_shift_chi_and_sign():
    """Two cavity Ramseys at one drive: with the qubit in e the mode is chi lower, so the fringe is chi faster."""
    t = 0.01 * np.arange(1, 301)
    pulls = []
    for s in SEEDS:
        g = 0.5 + 0.4 * np.cos(2 * np.pi * 3.00 * t) * np.exp(-t / 2) + 0.03 * RNG(s).standard_normal(t.size)
        e = 0.5 + 0.4 * np.cos(2 * np.pi * 3.25 * t) * np.exp(-t / 2) + 0.03 * RNG(100 + s).standard_normal(t.size)
        r = ramsey_shift(fit_ramsey(t, g, 3.0), fit_ramsey(t, e, 3.0))
        assert r["ok"]
        pulls.append((r["shift"] + 0.25) / r["shift_err"])
    assert_calibrated(pulls)
    bad = ramsey_shift(fit_ramsey(t, g, 3.0), fit_ramsey(t, e, 2.0))
    assert not bad["ok"] and "ramsey_freq differs" in bad["reason"]


def test_phase_fringe_on_the_contract():
    ph = 30.0 * np.arange(12)
    r = fit_phase_fringe(ph, cos_fringe(ph, -4.0, 2.0, 72.0) + 0.2 * RNG(1).standard_normal(12))
    assert r["ok"] and r["model"] == "cos_fringe" and r["n_phases"] == 12 and 0.3 < r["chi2_red"] < 3
    assert r["amp"] == pytest.approx(2.0, abs=4 * r["amp_err"]) and r["significance"] > 5


# ------------------------------------------------------------------------------------------------------- ef T1
def test_t1_ef_truth_and_pull():
    """Two exponentials, T1_ge fixed. The amplitudes and noise of the 0.40 mA runs (c76xj.11 principal axis, 50 reps:
    noise 0.52 per point) at 1000 reps, on a 1000 us scan: the error bars hold and the error is about 10 %."""
    t = np.linspace(0, 1000, 100)
    sig = 0.52 * np.sqrt(50 / 1000)
    for T1 in (65.0, 150.0):
        pulls, rel = [], []
        for s in SEEDS:
            y = exp_decay2(t, -1.7, 3.63, T1, 2.01, 373.0) + sig * RNG(s).standard_normal(t.size)
            r = fit_t1_ef(t, y, 373.0)
            assert r["ok"] and r["T1_ge"] == 373.0, r["reason"]
            pulls.append((r["T1"] - T1) / r["T1_err"])
            rel.append(r["T1_err"] / r["T1"])
        assert_calibrated(pulls)
        assert np.median(rel) < 0.12, np.median(rel)


def test_t1_ef_one_exponential_depends_on_the_axis():
    """The e population that f decays into has its own level: on an axis where it pulls the other way one
    exponential is far off, the two-exponential fit is not."""
    t = np.linspace(0, 1000, 100)
    noise = 0.02 * RNG(4).standard_normal(t.size)
    on_axis = exp_decay2(t, -1.7, 3.63, 100.0, 2.01, 373.0) + noise          # e term adds to the f term
    against = exp_decay2(t, -1.7, 3.63, 100.0, -2.01, 373.0) + noise         # e term against it
    one = [fit_t1(t, y)["T1"] for y in (on_axis, against)]
    two = [fit_t1_ef(t, y, 373.0)["T1"] for y in (on_axis, against)]
    assert abs(one[0] - one[1]) > 50 and all(abs(v - 100.0) < 3 for v in two), (one, two)


@pytest.mark.parametrize("y", [np.full(30, np.nan), np.ones(30), np.arange(3.0), "abc"])
@pytest.mark.parametrize("fn", [lambda x, y: fit_t1_ef(x, y, 300.0), fit_parity_revival, fit_vacuum_width,
                                fit_phase_fringe, lambda x, y: fit_n1_map(x, np.vstack([y, y])),
                                lambda x, y: fit_chevron(np.arange(3.0), x, np.vstack([y, y, y]))])
def test_m1_estimators_never_raise_on_bad_data(fn, y):
    x = np.linspace(0, 10, np.size(y)) if not isinstance(y, str) else "x"
    r = fn(x, y)
    assert r["ok"] is False and isinstance(r["reason"], str) and r["reason"]


def test_t1_ef_needs_a_qubit_t1():
    t = np.linspace(0, 500, 50)
    assert "T1_ge" in fit_t1_ef(t, np.exp(-t / 100), None)["reason"]
    assert "T1_ge" in fit_t1_ef(t, np.exp(-t / 100), -1.0)["reason"]


# ------------------------------------------------------------------------------------------- Kerr: fit and check
def test_kerr_fit_is_ok_where_only_the_check_refuses():
    """fit_kerr_ramsey says whether the fit converged; check_kerr_ramsey judges it (here: K not resolved by too few
    photons over the window). assess_kerr_ramsey is both."""
    from fitting.cavity_kerr import (
        assess_kerr_ramsey,
        check_kerr_ramsey,
        fit_kerr_ramsey,
    )
    from tests.test_cavity_kerr import G2A, RF, synthetic
    gains = np.sqrt(np.linspace(0.01, 0.05, 5)) / G2A    # |alpha|^2 <= 0.05: a clear fringe, K not resolved
    tr = synthetic(-50.0, 1.0, seed=2, gains=gains, noise=0.05, sign_check=False)
    fit = fit_kerr_ramsey(tr, RF, G2A)
    assert fit["ok"] and fit["rule"] == "Kerr Ramsey" and fit["n_points"] > 0
    why = check_kerr_ramsey(fit)
    assert why.startswith("K ") and assess_kerr_ramsey(tr, RF, G2A)["reason"] == why


# ------------------------------------------------------------------------------- real runs: values and decisions
def _chevron(code):
    a = arrays(code)
    return fit_chevron(a["freq_sweep"], a["xpts"], a["avgi"])


# code: (f0 of the generalised Rabi fit, autocal's verdict then, the verdict now). The old rule took the row of
# largest contrast (stored 'best'); the N = 1 map of the same run lies 0.02-0.07 MHz from f0 on the clean runs.
CHEVRONS = {
    "c6azd.12": (1986.0979, True, True), "cf96b.11": (1985.5039, True, True), "crjr8.11": (1984.9479, True, True),
    "c2mqj": (1986.0732, True, True), "c95a2.9": (1985.5068, True, True), "cyc74.12": (1998.6421, True, True),
    "c6vc4": (1998.0727, True, True), "cq29e.12": (1997.2938, True, True), "c3tf8": (1996.7141, True, True),
    # 0.40 mA f2-g3: the resonance at the lower window edge; the old rule refused .11 (best row at the edge) and
    # took .12; the rate fit finds f0 inside the window on both (the run's N = 1 map: 1996.263)
    "c2e3v.11": (1996.1835, False, True), "c2e3v.12": (1996.0284, True, True),
}


@pytest.mark.parametrize("code", sorted(CHEVRONS))
def test_ladder_chevron_runs(code):
    f0, autocal_ok, ok = CHEVRONS[code]
    assert RUNS[code]["autocal_ok"] is autocal_ok
    r = _chevron(code)
    assert r["f0"] == pytest.approx(f0, abs=2e-3)
    why = check_chevron(r, **AUTOCAL_LADDER) if r["ok"] else r["reason"]
    assert (why == "") is ok, why


def test_ladder_chevron_f0_is_nearer_the_n1_map_than_the_old_rule():
    """On the clean runs whose job has an N = 1 map of the same sideband: |f0 - N1| < |best - N1| on all 7."""
    n1 = {(r["code"].split(".")[0], r["node"].split(".")[2]): r["stored"]["median"] for r in RUNS.values()
          if r["family"] == "N1Map"}
    better = total = 0
    for code in CHEVRONS:
        key = (code.split(".")[0], RUNS[code]["node"].split(".")[2])
        if key not in n1 or code.startswith("c2e3v"):
            continue
        total += 1
        better += abs(_chevron(code)["f0"] - n1[key]) < abs(RUNS[code]["stored"]["best"] - n1[key])
    assert total == 7 and better == 7


@pytest.mark.parametrize("code", sorted(c for c, r in RUNS.items() if r["family"] == "N1Map"))
def test_n1_map_runs_match_autocal(code):
    run, a = RUNS[code], arrays(code)
    r = fit_n1_map(a["x_pts"], a["success"])
    assert r["center"] == pytest.approx(run["stored"]["median"], abs=1e-5)
    assert r["spread"] == pytest.approx(run["stored"]["spread"], rel=1e-3)
    change = r["center"] - run["stored"]["old"]
    ok = r["ok"] and check_n1_map(r, **N1_AUTOCAL) == "" and abs(change) < 0.3    # the step's 0.3 MHz jump limit
    assert ok is run["autocal_ok"] and change == pytest.approx(run["stored"]["change"], abs=1e-5)


@pytest.mark.parametrize("code", sorted(c for c, r in RUNS.items() if r["family"] == "ParityRevival"))
def test_parity_revival_runs_match_autocal(code):
    run, a = RUNS[code], arrays(code)
    r = fit_parity_revival(a["xpts"], a["avgi"], start=dict(amp=100, freq=0.1, phase_deg=0))
    assert r["revival_time"] == pytest.approx(run["stored"]["pi"], rel=1e-4)
    ok = (r["ok"] and check_rabi(r, min_snr=4.0, margin=0.03, max_start_dev_deg=None) == ""
          and within(r["revival_time"], run["config"]["revival_time"], max_rel=0.3))
    assert ok is run["autocal_ok"]


@pytest.mark.parametrize("code", sorted(c for c, r in RUNS.items() if r["family"] == "ParityFreq"))
def test_parity_freq_runs_match_autocal(code):
    run, a = RUNS[code], arrays(code)
    r = fit_lorentzian(a["xpts"], a["avgi"], drop_ends=False)
    assert r["f0"] == pytest.approx(run["stored"]["x0"], abs=1e-3)
    ok = (r["ok"] and check_line(r, a["xpts"], a["avgi"], drop_ends=False, **SPEC_AUTOCAL)["reason"] == ""
          and within(r["f0"], run["stored"]["old"], max_abs=10))
    assert ok is run["autocal_ok"]


@pytest.mark.parametrize("code", sorted(c for c, r in RUNS.items() if r["family"] == "CavityRamsey"))
def test_cavity_ramsey_runs_match_autocal(code):
    run, a = RUNS[code], arrays(code)
    r = fit_ramsey(a["xpts"], a["avgi"], run["stored"]["ramsey_freq"])
    assert r["freq"] == pytest.approx(run["stored"]["freq"], abs=1e-4)
    assert (check_ramsey(r, **RAMSEY_AUTOCAL) == "") is run["autocal_ok"]


@pytest.mark.parametrize("code", sorted(c for c, r in RUNS.items() if r["family"] == "ParityGain"))
def test_gain_to_alpha_runs_match_autocal(code):
    run, a = RUNS[code], arrays(code)
    st, cf = run["stored"], run["config"]
    r = fit_vacuum_width(a["xpts"], a["parity"], g2a_start=st["library_gain_to_alpha"])
    assert r["gain_to_alpha"] == pytest.approx(st["gain_to_alpha"], rel=1e-4)
    assert r["gain_to_alpha_err"] / r["gain_to_alpha"] == pytest.approx(st["rel_err"], rel=1e-3)
    assert r["contrast"] == pytest.approx(st["alpha_scale"], rel=1e-4) and r["rms"] == pytest.approx(st["rms"], rel=1e-3)
    assert r["offset_free"] == pytest.approx(st["offset_free_fit"], abs=2e-4)
    ok = (within(r["gain_to_alpha"], cf["gain_to_alpha"], max_rel=0.15) and within(r["contrast"], cf["alpha_scale"],
                                                                                    max_rel=0.15)
          and r["ok"] and check_vacuum_width(r, **VACUUM_AUTOCAL) == "")
    assert ok is run["autocal_ok"]


# the ef T1 runs of 12-17 (0.40 mA, 50 reps, 0 .. 495 us): one exponential on the principal axis (what the node
# stored), two exponentials with the configured qubit T1. At 50 reps the two-exponential error is 27-58 %: the e
# term is real, and this scan cannot measure T1_ef to 25 % (docs/log/2026-12-18_m1-fits.md: reps and span for 10 %).
T1EF = {"c2jw2": (95.39, 83.1), "c6by4": (102.8, 177.3), "c3ay2.11": (150.6, 116.0), "c76xj.11": (98.4, 64.6)}


@pytest.mark.parametrize("code", sorted(T1EF))
def test_t1_ef_runs(code):
    one_t1, two_t1 = T1EF[code]
    a, run = arrays(code), RUNS[code]
    y = principal(a["m_I"] + 1j * a["m_Q"])
    one = fit_t1(a["wait"], y)
    two = fit_t1_ef(a["wait"], y, run["config"]["T1_ge"])
    assert one["T1"] == pytest.approx(one_t1, rel=0.02) and two["T1"] == pytest.approx(two_t1, rel=0.02)
    assert two["ok"] and 0.25 < two["T1_err"] / two["T1"] < 0.6
    assert "T1 error" in check_t1(two)
