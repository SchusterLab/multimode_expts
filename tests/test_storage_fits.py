"""The storage, Floquet and acceptance estimators on the fitting contract (docs/labdev/fitting-contract.md): the storage
chevron (fit_chevron with STORAGE_FIT), the swap length Rabi, the swap error amplification (fit_swap_ea /
check_swap_ea), the Floquet error amplification, the phase matrix, convergence, the readout confusion and the walk.

Known truth on synthetic data (values, the pull spread of the errors over noise seeds, the failure cases with their
reasons), never raising on bad data, and real-run pins: every stored bf5 autocal run of these phases (12-11 to 12-14,
tests/data/storage_fits/runs.json.gz, tools/storage_fixture.py, labdev read only) evaluated by the autocal step
itself (tools/storage_replay.py) gives the decision of labdev 693ae77 (``pinned``), except the documented changes.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from fitting.chevron import (
    AUTOCAL_STORAGE,
    STORAGE_FIT,
    check_chevron,
    fit_chevron,
    next_window_center,
)
from fitting.error_amplification import fit_error_amplification
from fitting.models import decaysin, gaussian
from fitting.quality import EDGE, NOISE, UNRESOLVED, code_of
from fitting.rabi import SWAP_AUTOCAL, check_rabi, fit_length_rabi
from fitting.storage import (
    check_floquet_ea,
    check_stark_phase,
    check_swap_converged,
    check_swap_ea,
    fit_swap_ea,
    mirror_center,
    sharp_peak,
    stark_recentre,
)
from fitting.walk import (
    check_readout_confusion,
    check_walk,
    fit_readout_confusion,
    fit_walk,
)
from theory.qsim.agp_ensemble import ensemble_populations
from tools.storage_replay import evaluate

RNG = np.random.default_rng
SEEDS = range(40)
FIXTURE = Path(__file__).parent / "data" / "storage_fits" / "runs.json.gz"
RUNS = json.load(gzip.open(FIXTURE, "rt"))["runs"]
BY_CODE = {r["code"]: r for r in RUNS}


def assert_calibrated(pulls, lo=0.65, hi=1.4):
    p = np.asarray(pulls, float)
    assert np.all(np.isfinite(p))
    m, s = float(np.mean(p)), float(np.std(p))
    assert lo < s < hi and abs(m) < 0.6, (m, s)


def arrays(code):
    return {k: np.asarray(v, float) for k, v in BY_CODE[code]["arrays"].items()}


def family(name):
    return [r for r in RUNS if r["family"] == name]


# --------------------------------------------------------------------------------------------- storage chevron
def chevron(f0, rabi, freqs, t, noise=0.15, high=1.5, low=-5.5, tau=30.0, seed=3):
    """A swap from the photon-in-M1 level (high): P = rabi^2 / W^2 sin^2(pi W t), W = sqrt(rabi^2 + (f - f0)^2)."""
    rng = RNG(seed)
    z = []
    for f in freqs:
        w = np.sqrt(rabi ** 2 + (f - f0) ** 2)
        p = (rabi / w) ** 2 * np.sin(np.pi * w * t) ** 2 * np.exp(-t / tau)
        z.append(high + (low - high) * p + rng.normal(0, noise, t.size))
    return np.array(z)


T = 0.02 + 0.1 * np.arange(50)                          # autocal's storage chevron: 50 lengths 0.02-4.92 us


def test_storage_chevron_truth_and_pull():
    """M1-S4 at 0.40 mA: pi 1.69 us, 11 rows over 1.2 MHz, resonance off the window centre."""
    freqs = np.linspace(878.2, 879.4, 11)
    pulls, pis = [], []
    for s in SEEDS:
        r = fit_chevron(freqs, T, chevron(878.81, 1 / (2 * 1.69), freqs, T, seed=s), **STORAGE_FIT)
        assert r["ok"] and check_chevron(r, **AUTOCAL_STORAGE) == "", (r["reason"], check_chevron(r, **AUTOCAL_STORAGE))
        pulls.append((r["f0"] - 878.81) / r["f0_err"])
        pis.append(r["pi_length"])
    assert_calibrated(pulls)
    assert np.median(pis) == pytest.approx(1.69, rel=0.05)


def test_slow_swap_needs_the_storage_row_rule():
    """0.40 mA M1-S6 at gain 1500 (cc4hh, pi 14.7 us) and 3000 (c7mqr.2, pi 7.4 us): the resonant rows hold 0.56-0.75
    period and are the cleanest of the map (R^2 0.98-0.99). With the one-period rule of the ladder they drop out and
    the map is refused (4 rows); STORAGE_FIT (half a period) keeps them, as autocal's old storage fit did."""
    for code, f_len in (("cc4hh", 14.7), ("c7mqr.2", 7.41)):
        a = arrays(code)
        ladder = fit_chevron(a["freq_sweep"], a["xpts"], a["avgi"])
        storage = fit_chevron(a["freq_sweep"], a["xpts"], a["avgi"], **STORAGE_FIT)
        assert not ladder["ok"] or "oscillate" in check_chevron(ladder, **AUTOCAL_STORAGE), code
        assert storage["ok"] and check_chevron(storage, **AUTOCAL_STORAGE) == "", code
        assert storage["pi_length"] == pytest.approx(f_len, rel=0.2), code      # coarse; the length Rabi refines


def test_chevron_bracket_and_step_checks():
    freqs = np.linspace(878.5, 879.7, 11)
    r = fit_chevron(freqs, T, chevron(879.12, 1 / (2 * 1.15), freqs, T, noise=0.05), **STORAGE_FIT)
    assert check_chevron(r, **AUTOCAL_STORAGE) == "" and r["rows_below"] >= 3 and r["rows_above"] >= 3
    # the rate minimum not bracketed: every used row on one side of f0 (f0 still inside with half a step)
    why = check_chevron(dict(r, rows_below=0), **AUTOCAL_STORAGE)
    assert code_of(why) == EDGE and "bracketed" in why
    assert check_chevron(dict(r, rows_below=0), **dict(AUTOCAL_STORAGE, min_rows_each_side=0)) == ""
    # rows far too coarse for the swap rate (finding 16: 0.12 MHz steps, rabi 0.034 MHz)
    coarse = dict(r, rows_below=3, rows_above=3, step=0.12, step_rabi=0.12 / 0.034)
    why = check_chevron(dict(coarse, ok=True), **AUTOCAL_STORAGE)
    assert code_of(why) == UNRESOLVED and "too coarse" in why
    assert check_chevron(dict(coarse, ok=True), **dict(AUTOCAL_STORAGE, max_step_rabi=None)) == ""


def test_next_window_center_moves_to_f0_at_most_one_span():
    freqs = np.linspace(878.5, 879.7, 11)
    r = fit_chevron(freqs, T, chevron(879.62, 1 / (2 * 1.15), freqs, T, noise=0.05), **STORAGE_FIT)
    if r["ok"]:
        c = next_window_center(r)
        assert np.isnan(c) or (878.5 - 1.2 <= c <= 879.7 + 1.2 and abs(c - r["f0"]) < 1e-9 or c in (879.1 + 1.2,))
    assert np.isnan(next_window_center(dict(ok=False)))
    far = dict(ok=True, f0=900.0, lo=878.5, hi=879.7, rows_used=5, rate_rms_rel=0.1)
    assert next_window_center(far) == pytest.approx(879.1 + 1.2)


def test_storage_chevron_adapter_moves_the_window_on_an_edge():
    freqs = np.linspace(878.5, 879.7, 11)
    r = fit_chevron(freqs, T, chevron(879.75, 1 / (2 * 1.15), freqs, T, noise=0.05), **STORAGE_FIT)
    why = check_chevron(r, **AUTOCAL_STORAGE) if r["ok"] else r["reason"]
    assert code_of(why) == EDGE
    if r["ok"] and r["rate_rms_rel"] < 0.4 and r["rows_used"] >= 3:
        assert next_window_center(r) == pytest.approx(r["f0"], abs=1e-9)


def test_storage_chevrons_pinned():
    """The 19 stored storage chevrons: the decision of 693ae77 on every run; f0 within 5 kHz of its value (the old
    row fit had a free decay origin and a free decay; the contract's row fit fixes the origin; 0.6-4.8 kHz)."""
    runs = family("Chevron")
    assert len(runs) == 19
    for r in runs:
        e, p = evaluate(r), r["pinned"]
        assert (e["ok"], e["recentre"]) == (p["ok"], p["recentre"]), (r["code"], e["reason"], p["reason"])
        if p["ok"]:
            assert e["value"] == pytest.approx(p["value"], abs=0.005), r["code"]
        assert e["ok"] == r["autocal_ok"], r["code"]


# --------------------------------------------------------------------------------------------- swap length Rabi
def test_swap_rabi_start_level_and_sampling():
    """0.40 mA M1-S6 cc75h: a full-contrast oscillation at ~4 points per period that starts low."""
    x = 0.02 + 0.05 * np.arange(60)
    rng = RNG(4)

    def trace(period, start_high):
        for ph in (90.0, -90.0):
            y = decaysin(x, 2.8, 1 / period, ph, 50.0, -2.5, x[0])
            if (y[:3].mean() > -2.5) == start_high:
                return y + rng.normal(0, 0.1, x.size)
    low = fit_length_rabi(x, trace(2.2, False), start=dict(phase_deg=0))
    assert not low["start_high"] and "photon-in-M1" in check_rabi(low, **SWAP_AUTOCAL)
    fast = fit_length_rabi(x, trace(0.246, True), start=dict(phase_deg=0))
    assert check_rabi(fast, **SWAP_AUTOCAL) != ""
    good = fit_length_rabi(x, trace(2.2, True), start=dict(phase_deg=0))
    assert check_rabi(good, **SWAP_AUTOCAL) == ""
    assert good["pi_length"] == pytest.approx(1.1, rel=0.03) and good["start_high"]


def test_swap_rabis_pinned():
    runs = family("SwapRabi")
    assert len(runs) == 30
    for r in runs:
        e, p = evaluate(r), r["pinned"]
        assert (e["ok"], e["recentre"]) == (p["ok"], p["recentre"]), (r["code"], e["reason"], p["reason"])
        if p["ok"]:     # 2e-5: the fit's frequency bound is the Nyquist frequency and the node fits P(e) (12-18): cbj9d.4 1e-5
            assert e["value"] == pytest.approx(p["value"], rel=2e-5), r["code"]


# ------------------------------------------------------------------------------------- swap error amplification
def ea_rows(x, x0, n_pulses=(1, 3, 5, 7, 9, 11, 13), width=0.02, noise=0.02, seed=0):
    """Rows of an error amplification of a swap: P_e after N pi pulses of detuning d, a chevron in N (cyclic)."""
    rng = RNG(seed)
    rabi = 1 / (2 * 1.2)
    rows = []
    for n in n_pulses:
        d = (x - x0)
        w = np.sqrt(rabi ** 2 + d ** 2)
        p = (rabi / w) ** 2 * np.sin(np.pi * w * n * 1.2) ** 2
        rows.append(p + rng.normal(0, noise, x.size))
    return np.array(rows)


def test_mirror_center_truth_and_noise():
    x = np.linspace(868.5, 868.8, 75)
    rows = ea_rows(x, 868.66)
    c, q = mirror_center(x, rows)
    assert abs(c - 868.66) <= 1.5 * (x[1] - x[0]) and q > 0.9
    c, q = mirror_center(x, RNG(1).normal(size=(7, 75)))
    assert q < 0.6
    assert np.isnan(mirror_center(x, np.ones((7, 75)))[0])


def test_symmetry_fallback_needs_a_symmetric_pattern():
    """Finding 17: the coarse frequency step falls back to the mirror centre when the product fit fails. Rows of
    noise also have a mirror centre in the middle of the window, and their product passes the baseline test (a product
    of 7 noise rows is dark almost everywhere): the old rule wrote that centre. Now the pattern must be symmetric."""
    x = np.linspace(868.5, 868.8, 75)
    step = x[1] - x[0]
    for seed in range(10):
        rows = 0.5 + 0.2 * RNG(seed).normal(size=(7, 75))
        prod = np.clip(np.prod(rows, axis=0), 1e-6, None)
        r = fit_swap_ea(x, prod / prod.max(), rows)
        v = check_swap_ea(r, param="frequency", fine=False, step=step)
        assert v["reason"] and v["how"] != "symmetry", (seed, v, r["mirror_corr"])
        old = check_swap_ea(r, param="frequency", fine=False, step=step, min_mirror_corr=-np.inf)
        if old["how"] == "symmetry":                  # the old rule (no quality limit) passed this noise
            assert not old["reason"]
    # a symmetric pattern whose product fit failed still passes by its mirror centre
    rows = np.array([0.05 + 0.9 * np.exp(-((x - 868.66) / (0.06 / (k + 1))) ** 2) for k in range(7)])
    rows += 0.02 * RNG(5).normal(size=rows.shape)
    prod = np.prod(np.clip(rows, 0.01, None), axis=0)
    r = fit_swap_ea(x, prod / prod.max(), rows)
    r_bad = dict(r, ok=False, reason="no fit")
    v = check_swap_ea(r_bad, param="frequency", fine=False, step=step)
    assert not v["reason"] and v["how"] == "symmetry" and abs(v["value"] - 868.66) < 2 * step


def test_spike_guard_drops_an_isolated_first_point():
    """A Gaussian at 1998.09 (sigma 0.015) plus a spike at point 0 twice its height (v2 first-point bump)."""
    x = np.linspace(1997.9, 1998.29, 50)
    prod = 0.5 * np.exp(-(x - 1998.09) ** 2 / (2 * 0.015 ** 2)) + 0.03 + 0.01 * RNG(1).standard_normal(50)
    prod[0] = 1.0
    r = fit_swap_ea(x, prod, np.tile(prod, (3, 1)))
    assert r["first_point_dropped"] and len(r["_x"]) == 49 and r["_y"].max() == 1
    assert abs(r["center"] - 1998.09) < 0.005
    assert abs(fit_error_amplification(x, prod)["center"] - 1998.09) > 0.05
    edge = np.exp(-(x - x[0]) ** 2 / (2 * 0.02 ** 2)) + 0.02          # a real edge peak is several points wide
    assert not fit_swap_ea(x, edge / edge.max())["first_point_dropped"]


@pytest.mark.parametrize("plateau", [False, True])
def test_coarse_gain_needs_a_low_baseline(plateau):
    """12-14 S7 c7e3c: a plateau over half the window passed with R^2 0.87 and wrote a wrong gain."""
    x = np.linspace(7800, 10500, 75)
    prod = 1 / (1 + np.exp((x - 9300) / 80)) + 0.02 if plateau else np.exp(-0.5 * ((x - 9100) / 150) ** 2) + 0.02
    r = fit_swap_ea(x, prod / prod.max())
    v = check_swap_ea(r, param="gain", baseline=True)
    assert bool(v["reason"]) is plateau
    if plateau:
        assert "no gain peak" in v["reason"] or "window end" in v["reason"]
    else:
        assert v["value"] == pytest.approx(9100, abs=30)


def test_gain_window_end_moves_the_window():
    x = np.linspace(7800, 10500, 75)
    prod = np.exp(-0.5 * ((x - 11000) / 300) ** 2) + 0.01 * RNG(2).random(75)
    v = check_swap_ea(fit_swap_ea(x, prod / prod.max()), param="gain")
    assert v["reason"] and v["recentre"] and v["how"] == "window end (optimum outside)" and v["value"] == x[-1]
    assert code_of(v["reason"]) == EDGE


def test_swap_ea_pull():
    x = np.linspace(868.5, 868.8, 75)
    pulls = []
    for s in SEEDS:
        prod = gaussian(x, 0.02, 1.0, 868.662, 0.012) + 0.03 * RNG(s).standard_normal(x.size)
        r = fit_swap_ea(x, prod / prod.max())
        assert r["ok"]
        pulls.append((r["center"] - 868.662) / r["center_err"])
    assert_calibrated(pulls)


def test_swap_eas_pinned():
    """208 stored storage error amplifications: the 693ae77 decision, value and window move of the node estimator
    (mmlab/calib/storage.py) on every coarse and fine frequency and gain scan. The 21 wide frequency scans of the
    pre-12-13 graph (ea_freq_wide) have no node any more."""
    runs = family("SwapEA")
    assert len(runs) == 208
    wide = 0
    for r in runs:
        e, p = evaluate(r), r["pinned"]
        if e is None:
            assert r["node"].endswith("ea_freq_wide")
            wide += 1
            continue
        assert (e["ok"], e["recentre"]) == (p["ok"], p["recentre"]), (r["code"], e["reason"], p["reason"])
        if p["ok"] or p["recentre"]:
            assert same(e["value"], p["value"]), r["code"]
    assert wide == 21


def same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and a == pytest.approx(b, rel=1e-9))


def test_symmetry_fallbacks_on_stored_runs_are_symmetric():
    """The stored coarse frequency scans that pass by the mirror centre (0.40 mA M1-S5 cf5hb.5, M1-S6 cgb5v): their
    rows are mirror symmetric (quality >= 0.75), so the finding-17 limit keeps them."""
    for code in ("cf5hb.5", "cgb5v"):
        a = arrays(code)
        r = fit_swap_ea(a["x_pts"], a["prod_avgi"], a["avgi"])
        v = check_swap_ea(r, param="frequency", fine=False, step=BY_CODE[code]["expt"]["step"])
        assert not v["reason"] and v["how"] == "symmetry" and r["mirror_corr"] > 0.75, (code, v, r["mirror_corr"])


def test_converged():
    assert check_swap_converged([(4000.0, 4030.0)], [(351.2, 351.2001)]) == ""
    assert "not converged" in check_swap_converged([(4000.0, 4050.0)], [(351.2, 351.2001)])
    assert "not converged" in check_swap_converged([(4000.0, 4030.0)], [(351.2, 351.2030)])
    assert code_of(check_swap_converged([], [(351.2, 351.2)])) == NOISE
    for r in family("Converged"):
        e, p = evaluate(r), r["pinned"]
        assert e["ok"] == p["ok"], r["code"]


# ------------------------------------------------------------------------------------------- Floquet and phases
def test_floquet_ea_rule():
    x = np.linspace(868.30, 868.40, 50)
    good = np.abs(gaussian(x, 0.02, 1.0, 868.356, 0.006) + 0.02 * RNG(1).standard_normal(x.size))
    good /= good.max()
    v = check_floquet_ea(fit_error_amplification(x, good), x, good)
    assert not v["reason"] and abs(v["value"] - 868.356) < 0.002 and not v["recentre"]
    edge = np.abs(gaussian(x, 0.02, 1.0, 868.396, 0.006) + 0.02 * RNG(2).standard_normal(x.size))
    edge /= edge.max()
    v = check_floquet_ea(fit_error_amplification(x, edge), x, edge)
    assert not v["reason"] or v["recentre"]
    flat = np.abs(1 + 0.01 * RNG(3).standard_normal(x.size))
    v = check_floquet_ea(fit_error_amplification(x, flat / flat.max()), x, flat / flat.max())
    assert v["reason"] and not v["peak"]


def test_stark_phase_rule():
    x = np.linspace(-1.6, 4.4, 51)
    y = np.abs(gaussian(x, 0.02, 1.0, 1.9, 0.4) + 0.01 * RNG(1).standard_normal(x.size))
    r = fit_error_amplification(x, y / y.max(), periodic=True)
    assert check_stark_phase(r, x, max_err=0.5) == "" and abs(r["center"] - 1.9) < 0.05
    assert "error" in check_stark_phase(dict(r, center_err=0.7), x, max_err=0.5)
    y = np.abs(gaussian(x, 0.02, 1.0, 4.3, 0.4) + 0.01 * RNG(1).standard_normal(x.size))
    r = fit_error_amplification(x, y / y.max(), periodic=True)
    why = check_stark_phase(r, x, max_err=0.5)
    assert why == "" or (code_of(why) == EDGE and stark_recentre(r, x, max_err=0.5))


def test_floquet_and_phases_pinned():
    runs = family("FloquetEA") + family("StarkPhase")
    assert len(runs) == 54
    for r in runs:
        e, p = evaluate(r), r["pinned"]
        assert (e["ok"], e["recentre"]) == (p["ok"], p["recentre"]), (r["code"], e["reason"], p["reason"])
        # the node fits P(e) (12-18), not raw I: the product of the normalised traces moves the Floquet gain by up
        # to 1.5e-4 (c2rva.3 20142 vs 20145 DAC) and the phases by 1e-6 rad
        if p["value"] is None:
            assert e["value"] is None, r["code"]
        else:
            assert e["value"] == pytest.approx(p["value"], rel=2e-4, abs=1e-5), r["code"]


# ------------------------------------------------------------------------------------------- acceptance walk
STORS = [4, 5, 6, 7]
G = np.full(4, 0.0195)


def test_readout_confusion_truth_and_reasons():
    good = np.stack([np.eye(4) * 0.8 + 0.05] * 5, axis=2)
    r = fit_readout_confusion(good, shots=10000)
    assert r["ok"] and r["fidelity_n0"] == pytest.approx(0.85) and r["fidelity_n3_err"] == pytest.approx(
        np.sqrt(0.85 * 0.15 / 10000))
    assert check_readout_confusion(r) == ""
    bad = good.copy()
    bad[:, :, -1] = np.eye(4) * 0.2 + 0.2
    why = check_readout_confusion(fit_readout_confusion(bad))
    assert "diagonal 0.40" in why and "step 4" in why
    assert not fit_readout_confusion(np.ones((4, 4)))["ok"]
    assert not fit_readout_confusion(np.full((4, 4, 2), np.nan))["ok"]


def test_walk_fidelity_is_one_for_the_model_and_drops_for_a_stuck_walk():
    t = np.arange(0, 161) * 0.3205
    p = ensemble_populations(3, [[0.0] * 4], G, -0.0464, STORS, [[3, 0, 0, 0, 0]], [0, *STORS], t)[0]
    r = fit_walk(t, p, p, 3, G)
    assert r["ok"] and r["fidelity"] == pytest.approx(1.0) and r["m1_rms"] == 0 and check_walk(r) == ""
    stuck = np.zeros_like(p)
    stuck[:, 0] = 3.0
    s = fit_walk(t, stuck, p, 3, G)
    assert s["fidelity"] < 0.9 and "leave M1" in check_walk(s)
    assert not fit_walk(t[:10], p, p, 3, G)["ok"]
    assert not fit_walk(t, p, p, 3, [0.0])["ok"]


def test_stored_walks_and_calibrations():
    """0.15 mA, 12-12 (cxax4, cae45): the walk numbers autocal stored, recomputed (model from the stored coupling,
    cycle and Kerr); the decisions of 693ae77."""
    for r in family("Walk") + family("ReadoutConfusion"):
        e, p = evaluate(r), r["pinned"]
        assert e["ok"] == p["ok"] == r["autocal_ok"], r["code"]
        if r["family"] == "Walk":
            for k in ("m1_rms", "spread", "m1_min"):
                assert e["keys"][k] == pytest.approx(r["stored"][k], rel=1e-4), (r["code"], k)
        else:
            mats = arrays(r["code"])["multiparity_confusion_matrices"]
            f = fit_readout_confusion(mats)
            assert f["min_diagonal"] == pytest.approx(min(r["stored"]["min_diagonal"]), abs=1e-4)
            assert 0.55 < f["fidelity_n3"] < f["fidelity_n0"] <= 1


# ------------------------------------------------------------------------------------------- never raises
@pytest.mark.parametrize("bad", [np.array([]), np.full(20, np.nan), np.ones(20), np.arange(3.0)])
def test_estimators_never_raise(bad):
    x = np.linspace(0, 1, bad.size) if bad.size else bad
    for r in (fit_swap_ea(x, bad, np.tile(bad, (3, 1)) if bad.size else None),
              fit_readout_confusion(bad), fit_chevron([1, 2, 3], x, np.tile(bad, (3, 1)) if bad.size else bad,
                                                      **STORAGE_FIT)):
        assert r["ok"] is False and r["reason"], r
    v = check_swap_ea(fit_swap_ea(x, bad), param="frequency", step=0.01)
    assert v["reason"] and not v["recentre"]
    assert check_floquet_ea(fit_error_amplification(x, bad), x, bad)["reason"]
    assert check_stark_phase(fit_error_amplification(x, bad), x)
    c, i = sharp_peak(bad)
    assert i is None or not c > 0


# ------------------------------------------------------------------- the Experiments read the named results
def bare(cls, expt, data, device=None):
    """An Experiment as from_h5file makes it (cfg and data only)."""
    from slab import AttrDict
    x = cls.__new__(cls)
    x.cfg = AttrDict(dict(expt=expt, device=device or dict(readout=dict(phase=[0.0], threshold=[0.0]))))
    x.data = data
    return x


@pytest.fixture
def agg():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yield
    plt.close("all")


def test_sideband_general_1d_and_2d(agg, monkeypatch):
    """SidebandGeneralExperiment: the 1D swap length Rabi (assess_length_rabi, with the positional copy the notebooks
    index) and the 2D storage chevron (fit_chevron, STORAGE_FIT, TRUST_STORAGE) are the trust results; display()
    draws them from the named results. The stored chevron c33z4.2 (0.40 mA M1-S4) is trusted at its f0."""
    import matplotlib.pyplot as plt

    from experiments.single_qubit.sideband_general import SidebandGeneralExperiment
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    x = 0.02 + 0.05 * np.arange(60)
    y = decaysin(x, 2.8, 1 / 2.2, 90.0, 50.0, -2.5, x[0]) + RNG(4).normal(0, 0.1, x.size)
    e = bare(SidebandGeneralExperiment, dict(qubits=[0], flux_drive=["low", 879.0, 9000, 0]),
             dict(xpts=x, avgi=y, avgq=0.1 * y, amps=np.abs(y)))
    e.analyze()
    assert e.trusted() and e.trust_result["pi_length"] == pytest.approx(1.1, rel=0.03)
    assert e.data["lenrabi_pi_length"] == pytest.approx(e.trust_result["pi_length"])
    assert np.shape(e.data["fit_avgi"]) == (6,) and e.data["fit_avgi"][1] == pytest.approx(1 / 2.2, rel=0.03)
    assert e.display() is not None
    a = arrays("c33z4.2")
    c = bare(SidebandGeneralExperiment, dict(qubits=[0]), dict(freq_sweep=a["freq_sweep"],
                                                               xpts=np.tile(a["xpts"], (11, 1)), avgi=a["avgi"]))
    c.analyze()
    assert c.trusted() and c.chevron["f0"] == pytest.approx(878.811, abs=0.002) and c.data["chevron_ok"] == 1.0
    assert c.display() is not None
    assert not hasattr(c, "chevron_analysis")


def test_flux_spectroscopy_named_line(agg, monkeypatch):
    """FluxSpectroscopyF0g1Experiment: assess_lorentzian on all points of I is the trust result; the positional
    fit_<ch> keeps the old Spectroscopy layout [offset, height, f0, width]."""
    import matplotlib.pyplot as plt

    from experiments.single_qubit.rf_flux_spectroscopy_f0g1 import (
        FluxSpectroscopyF0g1Experiment,
    )
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    a = arrays("c33z4")                              # 0.40 mA M1-S4 spectroscopy, line at 879.03 MHz
    e = bare(FluxSpectroscopyF0g1Experiment, dict(), dict(xpts=a["xpts"], avgi=a["avgi"], avgq=0 * a["avgi"] + 0.1,
                                                          amps=np.abs(a["avgi"])))
    e.analyze()
    assert e.trusted(), e.trust_reason()
    assert e.trust_result["f0"] == pytest.approx(BY_CODE["c33z4"]["stored"]["weak_line"], abs=1e-6)
    assert e.data["fit_avgi"][2] == pytest.approx(e.trust_result["f0"]) and np.shape(e.data["fit_err_avgi"]) == (4, 4)
    assert e.display() is not None


def test_stark_amplification_named_peak():
    """SidebandStarkAmplificationExperiment: the periodic product fit, judged by check_stark_phase (STARK_TRUST),
    from the stored rows of czs2k (0.15 mA phase matrix S4 <- S5, fine pass): trusted at the stored phase."""
    from experiments.qsim.sideband_stark import SidebandStarkAmplificationExperiment
    r = BY_CODE["czs2k"]
    a = arrays("czs2k")
    ig, ie = r["levels"]
    e = bare(SidebandStarkAmplificationExperiment, dict(), dict(xpts=a["xpts"], avgi=a["avgi"]),
             device=dict(readout=dict(Ig=[ig], Ie=[ie])))
    e.analyze()
    assert e.trusted(), e.trust_reason()
    assert e.estimate["center"] == pytest.approx(r["stored"]["fit"], abs=1e-4)
    assert e.data["fit_avgi"][2] == pytest.approx(e.estimate["center"])


def test_error_amplification_trust_rule():
    from experiments.single_qubit.error_amplification import (
        ErrorAmplificationExperiment,
    )
    x = np.linspace(868.5, 868.8, 75)
    prod = gaussian(x, 0.02, 1.0, 868.66, 0.012) + 0.02 * RNG(1).standard_normal(x.size)
    rows = np.tile(np.clip(prod, 0.01, None) ** (1 / 7), (7, 1)) * 8.9 - 6.3     # P_e rows whose product is prod
    e = bare(ErrorAmplificationExperiment, dict(pulse_type=["storage", "M1-S4", "pi", 0]), dict(x_pts=x, avgi=rows),
             device=dict(readout=dict(Ig=[-6.3], Ie=[2.6])))
    e.analyze()
    assert e.trusted() and e.estimate["center"] == pytest.approx(868.66, abs=0.002)
    flat = bare(ErrorAmplificationExperiment, dict(pulse_type=["storage", "M1-S4", "pi", 0]),
                dict(x_pts=x, avgi=-1.0 + 0.5 * RNG(2).standard_normal((7, 75))),
                device=dict(readout=dict(Ig=[-6.3], Ie=[2.6])))
    flat.analyze()
    assert not flat.trusted()


def test_sideband_t1_and_cavity_t2(agg, monkeypatch):
    import matplotlib.pyplot as plt

    from experiments.qsim.qsim_cavity_t2 import QsimCavityT2Experiment
    from experiments.single_qubit.sideband_t1_general import SidebandT1GeneralExperiment
    from fitting.models import exp_decay
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    t = np.linspace(0, 3000, 61)
    y = exp_decay(t, -2.0, 6.0, 900.0) + 0.1 * RNG(3).standard_normal(t.size)
    e = bare(SidebandT1GeneralExperiment, dict(), dict(xpts=t, avgi=y, avgq=0.2 * y, amps=np.abs(y)))
    e.analyze()
    assert e.trusted() and e.trust_result["T1"] == pytest.approx(900, rel=0.1)
    assert e.data["fit_avgi"][3] == pytest.approx(e.trust_result["T1"]) and e.data["fit_avgi"][2] == 0
    assert e.display() is not None
    tt = 0.02 + 0.5 * np.arange(101)
    yy = decaysin(tt, 3.0, 0.21, 90.0, 300.0, -2.0, tt[0]) + 0.1 * RNG(5).standard_normal(tt.size)
    c = bare(QsimCavityT2Experiment, dict(ramsey_freq=0.2, init_stor=4), dict(xpts=tt, avgi=yy, avgq=0.3 * yy))
    c.analyze()
    assert c.trusted(), c.trust_reason()
    assert c.trust_result["freq"] == pytest.approx(0.21, abs=0.002)
    assert c.display() is not None
