"""The storage, Floquet and acceptance nodes of mmlab/calib without a board: declared reads, the graph, the seed
rules, the estimators on synthetic data with known truth. The physics runs (sim board) are in
tests/labdev/test_calib_storage_sim.py."""
from __future__ import annotations

import pytest

from mmlab import calib
from mmlab.calib import storage as C
from mmlab.core import node as N
from tests.test_calib_nodes import bf5_device

STOR = [n for n in C.storage_nodes((1, 4, 6, 7))]


@pytest.mark.parametrize("nd", STOR, ids=[n.name for n in STOR])
def test_each_storage_node_reads_exactly_what_it_declares(nd):
    au = N.audit(nd, bf5_device())
    assert au.ok, f"{nd.name}: declared but not read {au.unused}; pulse keys not declared {au.undeclared}"


# ---- the graph ------------------------------------------------------------------------------------------------------
def test_storage_graph_order_groups_and_restart():
    g = calib.graphs(stors=(4, 6))["storage"]
    names = [n.name for n in g]
    one = ["seed", "spec", "gain_seed", "chevron", "lenrabi", "ea_freq_coarse", "ea_gain", "ea_freq_fine",
           "ea_gain_fine", "ea_freq_fine2"]
    assert names == [f"M1-S4.{x}" for x in one] + [f"M1-S6.{x}" for x in one]
    assert all(n.group == n.name.split(".")[0] and n.skippable for n in g)
    assert g["M1-S4.ea_gain_fine"].restart_at == g["M1-S4.ea_freq_fine2"].restart_at == "M1-S4.ea_freq_fine"
    e = g.edges
    assert "M1-S4.lenrabi" in e["M1-S4.chevron"] and "M1-S4.ea_freq_coarse" in e["M1-S4.lenrabi"]
    assert "M1-S4.chevron" in e["M1-S4.gain_seed"] and "M1-S4.gain_seed" in e["M1-S4.spec"]
    # the seed of S6 reads the other modes' frequencies (finding 5): S4's result reaches it
    assert "M1-S6.seed" in e["M1-S4.ea_freq_fine2"]
    # a new f0-g1 pulse (ladder) reaches every storage node that prepares the photon
    by = calib.rerun_by_phase(["M1:ladder.f0-g1.pi.freq"], stors=(4,))
    assert by["storage"][0] == "M1-S4.spec" and "M1-S4.seed" not in by["storage"]


# ---- seeds ----------------------------------------------------------------------------------------------------------
def _dev_with(**rows):
    from mmlab.core.device import Device
    d = bf5_device()
    v = {t: dict(kv) for t, kv in d.values.items()}
    for t, kv in rows.items():
        v[t].update(kv)
    return Device.from_values(v, None)


def _seed(dev, k):
    nd = calib.graphs(stors=(k,))["storage"][f"M1-S{k}.seed"]
    return nd(N.view(dev, nd))


def test_seed_replaces_a_stale_frequency_from_the_m2_offset():
    """Finding 13: the stored S7 seed at 0.40 mA was 1447.78 MHz (22 MHz off; calibrated 1425.62). The M2-S7 row and
    the median offset of S1-S6 give it within 1 MHz (finding 5); a value within SEED_TOL is kept."""
    true = bf5_device().get("M1-S7", "swap.freq")
    out = _seed(_dev_with(**{"M1-S7": {"swap.freq": 1447.78}}), 7)
    assert out["M1-S7:swap.freq"] == pytest.approx(true, abs=1.0)
    assert _seed(bf5_device(), 7) == {}
    assert _seed(_dev_with(**{"M1-S7": {"swap.freq": -1.0}}), 7)["M1-S7:swap.freq"] == pytest.approx(true, abs=1.0)


def test_gain_seed_uses_the_shift_model_and_the_linear_rate():
    """Finding 15 (0.40 mA M1-S6): the swap at gain 1500 DAC (1247.067 MHz, pi 14.71 us) and a weak line at 1000 DAC;
    at 3000 DAC the model puts it where it was measured (1247.425 MHz, pi 7.41 us) within the shift-model error."""
    from theory.storage_seeds import fit_shift
    dac = 1 / 32766
    # a weak line consistent with the two measured points (shift model through them)
    f0, a = fit_shift([(1500, 1247.067), (3000, 1247.425)])
    fl = f0 + a * 1000 ** 2
    dev = _dev_with(**{"M1-S6": {"swap.freq": 1247.067, "swap.gain": 1500 * dac, "swap.pi": 14.71,
                                 "swap.line_freq": fl, "swap.line_gain": 1000 * dac}})
    nd = calib.graphs(stors=(6,))["storage"]["M1-S6.gain_seed"]
    assert nd(N.view(dev, nd)) == {}                                   # no working gain asked: nothing
    out = nd(N.view(dev, nd), gain=3000 * dac)
    assert out["M1-S6:swap.freq"] == pytest.approx(1247.425, abs=1e-6)
    assert out["M1-S6:swap.pi"] == pytest.approx(7.355, abs=1e-3)       # rate linear in gain (measured 7.41)
    assert out["M1-S6:swap.gain"] == pytest.approx(3000 * dac)


# ---- convergence and the estimators ---------------------------------------------------------------------------------
def test_convergence_is_the_check_of_the_last_fine_nodes():
    dev = bf5_device()
    g = calib.graphs(stors=(4,))["storage"]
    gain = dev.get("M1-S4", "swap.gain")
    freq = dev.get("M1-S4", "swap.freq")
    m = g["M1-S4.ea_gain_fine"](N.view(dev, g["M1-S4.ea_gain_fine"]))
    assert m.check(dict(ok=True, value=gain * 1.005)).ok
    v = m.check(dict(ok=True, value=gain * 1.012))
    assert not v.ok and v.reason == N.Reason.NOT_CONVERGED
    m = g["M1-S4.ea_freq_fine2"](N.view(dev, g["M1-S4.ea_freq_fine2"]))
    assert m.check(dict(ok=True, value=freq + 0.001)).ok
    assert m.check(dict(ok=True, value=freq + 0.002)).reason == N.Reason.NOT_CONVERGED
    m = g["M1-S4.ea_freq_fine"](N.view(dev, g["M1-S4.ea_freq_fine"]))
    assert m.check(dict(ok=True, value=freq + 0.05)).ok                # not a convergence node


def _chevron_data(f0, om, freqs, t, ig=-3.0, ie=4.0, noise=0.03, seed=3, tau=30.0):
    """Known truth as P(e) -> I: the photon in M1 (e) at t = 0, generalised Rabi swap to the storage."""
    import numpy as np

    from mmlab.core.run import Data
    rng = np.random.default_rng(seed)
    z = []
    for f in freqs:
        w = np.sqrt(om ** 2 + (2 * np.pi * (f - f0)) ** 2)
        p = 1 - (om / w) ** 2 * np.sin(w * t / 2) ** 2 * np.exp(-t / tau)
        z.append(ig + (ie - ig) * (p + rng.normal(0, noise, t.size)) + 1j * rng.normal(0, 0.1, t.size))
    return Data(x=dict(freq=np.asarray(freqs), length=t), units={}, z=dict(m=np.array(z)), shots={}, reads=["m"],
                report={})


def test_chevron_estimator_known_truth_and_the_edge_rule():
    import numpy as np

    from theory.storage_seeds import chevron_window
    f0, pi = 878.81, 1.68
    w = chevron_window(f0 + 0.2, pi)
    freqs = np.linspace(w["sweep_start"], w["sweep_stop"], w["sweep_npts"])
    t = w["start"] + w["step"] * np.arange(w["expts"])
    r = C.fit_chevron_node(-3.0, 4.0)(_chevron_data(f0, np.pi / pi, freqs, t))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(f0, abs=0.01) and r["pi_length"] == pytest.approx(pi, rel=0.05)
    assert r["pe_start"] > 0.9 and r["pe_min"] < 0.1
    # the resonance outside the window: EDGE, and the window moves onto the fitted f0 (finding 4)
    w = chevron_window(f0 + 0.85, pi)
    freqs = np.linspace(w["sweep_start"], w["sweep_stop"], w["sweep_npts"])
    r = C.fit_chevron_node(-3.0, 4.0)(_chevron_data(f0, np.pi / pi, freqs, t))
    assert not r["ok"] and r["reason_code"] == "edge", r["reason"]
    assert r["next_center"] == pytest.approx(f0, abs=0.05)
    # no swap (flat at the bright level): refused, no window move
    r = C.fit_chevron_node(-3.0, 4.0)(_chevron_data(f0, 1e-4, freqs, t))
    assert not r["ok"] and not np.isfinite(r["next_center"])



def test_spec_window_is_the_jump_limit():
    """The spectroscopy scans +- max_jump (6 MHz) around the stored swap in 0.08 MHz steps: a line outside is refused
    (CHANGE_TOO_LARGE) and a wider window only lets the fit take another feature (bf5 0.40 mA M1-S6, 12-18, cn3w2: the
    old 32 MHz window held the gain-dependent feature 14 MHz below, finding 15)."""
    dev = bf5_device()
    nd = calib.graphs(stors=(6,))["storage"]["M1-S6.spec"]
    m = nd(N.view(dev, nd))
    f = dev.get("M1-S6", "swap.freq")
    x = m.scan.coords[0].values
    assert x.min() == pytest.approx(f - 6.0) and x.max() == pytest.approx(f + 6.0)
    assert x[1] - x[0] == pytest.approx(0.08)
    assert m.check(dict(ok=True, f0=f - 5.9)).ok
    assert m.check(dict(ok=True, f0=f - 14.4)).reason == N.Reason.CHANGE_TOO_LARGE


def test_ea_gain_moves_its_window_on_an_edge_the_estimator_did_not_move():
    """bf5 0.40 mA M1-S7 12-18 (cmvw5): the gain product peak at the low end of the window (EDGE, no recentre from
    check_swap_ea). The node moves the window so that end is its centre (the old phase's "window moved"); a frequency
    scan keeps the estimator's rule; the estimator's own recentre still wins. ea_gain also widens after noise."""
    dev = bf5_device()
    g = calib.graphs(stors=(7,))["storage"]
    nd = g["M1-S7.ea_gain"]
    m = nd(N.view(dev, nd))
    x = m.scan.coords[0].values
    lo, hi = float(x.min()), float(x.max())
    edge = dict(ok=False, reason="center at the edge", reason_code="edge", recentre=False)
    assert m.recentre(dict(edge, value=lo + 0.01 * (hi - lo))) == {"center": pytest.approx(lo)}
    assert m.recentre(dict(edge, value=hi - 0.01 * (hi - lo))) == {"center": pytest.approx(hi)}
    assert m.recentre(dict(edge, value=0.3, recentre=True)) == {"center": 0.3}
    assert m.recentre(dict(ok=False, reason="low signal-to-noise", reason_code="noise", value=lo)) is None
    f = g["M1-S7.ea_freq_coarse"]
    mf = f(N.view(dev, f))
    xf = mf.scan.coords[0].values
    assert mf.recentre(dict(edge, value=float(xf.min()))) is None
    assert nd.extra_rules == ("widen_noise",) and g["M1-S7.ea_gain_fine"].extra_rules == ()
