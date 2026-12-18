"""The ladder and manipulate nodes of mmlab/calib/m1.py (and the new qubit t1_ef node) without a board: every node's
declared reads are exactly what it reads on the bf5 configuration (flux-0.40mA through the native map), the graph
edges and re-run sets within and across phases, the seed rules on known values and on the stored bf5 table, the
estimators' verdicts (recentre only for a clean peak at the edge, the N = 1 jump as a change limit, the confusion
correction), and real-data pins from stored bf5 runs (tests/data/m1_fits). The physics runs (sim board, known
truth) are in tests/labdev/test_calib_m1_sim.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mmlab import calib
from mmlab.calib import m1 as C
from mmlab.calib import qubit as Cq
from mmlab.core import node as N
from mmlab.core.device import Device
from mmlab.core.run import Data
from tests.test_calib_nodes import bf5_device

RUNS = {r["code"]: r for r in json.loads((Path(__file__).parent / "data" / "m1_fits" / "runs.json")
                                         .read_text())["runs"]}
ALL = [n for nodes in C.phases(top=3).values() for n in nodes]


def data(x: dict, z, shots=None) -> Data:
    return Data(x=x, units={}, z={"m": np.asarray(z)}, shots=shots or {}, reads=["m"], report={})


# ---- declarations --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("nd", ALL, ids=[n.name for n in ALL])
def test_each_node_reads_exactly_what_it_declares(nd):
    au = N.audit(nd, bf5_device())
    assert au.ok, f"{nd.name}: declared but not read {au.unused}; pulse keys not declared {au.undeclared}"


def test_t1_ef_reads_the_qubit_t1():
    au = N.audit(Cq.t1_ef, bf5_device())
    assert au.ok and "q:qubit.T1" in au.read


def test_a_stale_declaration_fails_the_audit():
    """Mutation: the ramsey of g1-e1 declares one more key (as when it stops reading the chi)."""
    nd = calib.graphs()["ladder"]["g1-e1.ramsey"]
    nd = nd.variant(nd.name, reads=[*nd.reads, "M1:chi_ge"])
    assert N.audit(nd, bf5_device()).unused == ["M1:chi_ge"]


def test_an_undeclared_read_is_refused():
    """Mutation: the f1-g2 chevron without the f0-g1 sideband keys (|1> needs them) reads an undeclared key."""
    nd = calib.graphs()["ladder"]["f1-g2.chevron"]
    nd = nd.variant(nd.name, reads=[k for k in nd.reads if "f0-g1" not in k])
    with pytest.raises(N.UndeclaredRead, match="f0-g1"):
        N.audit(nd, bf5_device())


# ---- the graph -----------------------------------------------------------------------------------------------------
def test_ladder_order_and_names():
    names = [n.name for n in calib.graphs(top=2)["ladder"]]
    assert names[:5] == ["g0-e0.seed", "g0-e0.ramsey", "g0-e0.amprabi", "g0-e0.ea_pi_gain", "g0-e0.ea_hpi_gain"]
    assert names[5:9] == ["e0-f0.seed", "e0-f0.ramsey", "e0-f0.amprabi", "e0-f0.ea_pi_gain"]
    assert names[9:15] == [f"f0-g1.{s}" for s in ("qspec", "chevron", "lenrabi", "ea_freq", "n1_map", "lenrabi_final")]
    assert names[15] == "g1-e1.seed" and names[-6] == "f1-g2.seed" and names[-1] == "f1-g2.lenrabi_final"
    assert len(names) == 29                  # g1-e1 has no pi/2 node; f1-g2 has a seed and no spectroscopy
    assert "f1-g2.qspec" not in names and "f1-g2.chevron" in calib.graphs()["ladder"].edges["f1-g2.seed"]
    assert [n.name for n in calib.graphs()["manipulate"]] == ["revival_time", "parity_freq", "cavity_ramsey",
                                                             "single_shot_ar", "gain_to_alpha"]


def test_ladder_edges():
    g = calib.graphs()["ladder"]
    e = g.edges
    assert "g0-e0.ramsey" in e["g0-e0.seed"] and "g0-e0.amprabi" in e["g0-e0.ramsey"]
    # an e rung plays g<n>-e<n> around it; a sideband needs both rungs; |1> needs the f0-g1 sideband
    assert {"e0-f0.ramsey", "f0-g1.qspec", "g1-e1.ramsey"} <= set(e["g0-e0.ea_pi_gain"])
    assert "g1-e1.ramsey" in e["f0-g1.lenrabi_final"] and "g1-e1.seed" not in e["f0-g1.lenrabi_final"]
    assert "f1-g2.seed" in e["f0-g1.n1_map"] and "f1-g2.seed" in e["e1-f1.ramsey"]
    # the g0-e0 pi/2 is not played by any later node of the ladder
    assert e["g0-e0.ea_hpi_gain"] == []
    # what a new f1-g2 length makes run again
    assert g.rerun(["M1:ladder.f1-g2.pi.length"]) == ["f1-g2.ea_freq", "f1-g2.n1_map", "f1-g2.lenrabi_final"]


def test_manipulate_edges():
    e = calib.graphs()["manipulate"].edges
    assert e["revival_time"] == ["parity_freq", "single_shot_ar", "gain_to_alpha"]
    assert e["parity_freq"] == ["cavity_ramsey", "gain_to_alpha"]
    assert e["single_shot_ar"] == ["gain_to_alpha"]


def test_edges_across_phases():
    g = calib.full_graph()
    assert "g0-e0.seed" in g.edges["ge_ramsey_fine"]                 # the rest-frame seed is the qubit f_ge
    assert "e0-f0.seed" in g.edges["ef_ramsey_fine"]
    assert "g0-e0.seed" in g.edges["ge_amprabi"]                     # the 10 % gain rule reads the qubit pi gain
    assert "revival_time" in g.edges["f0-g1.lenrabi_final"]           # |1> for the revival
    assert "cavity_ramsey" in g.edges["ge_ramsey_fine"]               # the slow pi is at f_ge
    # every node reads the readout, and the qubit phase ends with the readout calibration: a qubit change reaches
    # the whole ladder and the manipulate phase
    by = calib.rerun_by_phase(["q:qubit.pi_ef_gain"])
    assert by["ladder"][0] == "g0-e0.seed" and "single_shot_ar" in by["manipulate"]
    by = calib.rerun_by_phase(["M1:chi_ef"])
    assert by["qubit"] == [] and by["ladder"][0] == "e1-f1.seed" and "g1-e1.ramsey" not in by["ladder"]
    assert by["manipulate"] == []                                     # |1> does not use e1-f1
    assert calib.rerun_by_phase(["q:qubit.T1"])["ladder"] == []
    by = calib.rerun_by_phase(["M1:alpha_scale"])
    assert by.pop("manipulate") == ["gain_to_alpha"]
    # the acceptance port scans read all of M1 (the v1 Experiment takes the whole configuration; interim)
    assert by.pop("acceptance") == ["readout_calibration", "walk_n3"] and not any(by.values())


def test_photon_one_ramseys_write_the_measured_chi():
    """g1-e1.ramsey writes M1:chi_ge = new g1-e1 - g0-e0 (e1-f1: chi_ef); the photon-2 seeds read the rungs, not chi,
    so the chi keys only feed the next run's photon-1 seed."""
    g = calib.graphs(top=3)["ladder"]
    assert "M1:chi_ge" in g["g1-e1.ramsey"].writes and "M1:chi_ef" in g["e1-f1.ramsey"].writes
    assert not any("chi" in w for w in g["g0-e0.ramsey"].writes + g["g2-e2.ramsey"].writes)
    dev = bf5_device()
    nd = g["g1-e1.ramsey"]
    m = nd(N.view(dev, nd))
    p = m.propose(dict(delta=0.016))
    f0, f1 = dev.get("M1", "ladder.g0-e0.pi.freq"), dev.get("M1", "ladder.g1-e1.pi.freq")
    assert p["M1:chi_ge"] == pytest.approx(f1 + 0.016 - f0) and p["M1:ladder.g1-e1.pi.freq"] == pytest.approx(f1 + 0.016)


def test_t1_ef_follows_t1():
    g = calib.graphs()["qubit"]
    assert g.rerun(["q:qubit.T1"]) == ["t1_ef"] and "t1_ef" in g.edges["t1_ge"]


# ---- seeds ---------------------------------------------------------------------------------------------------------
def _dev(q=None, **m1):
    d = bf5_device()
    v = {t: dict(kv) for t, kv in d.values.items()}
    v["q"].update(q or {})
    v["M1"].update(m1)
    return Device.from_values(v, None)


def _seed(name, dev):
    nd = calib.graphs(top=3)["ladder"][name]
    return nd(N.view(dev, nd))


def test_rung_seed_photon_zero():
    """Rest frame: the qubit frequency; the stored gain if within 10 % of the qubit pi gain, else the qubit's; the
    calibrated pi/2 follows the new pi frequency."""
    dev = _dev(q={"qubit.f_ge": 3563.0004, "qubit.pi_gain": 0.21}, **{"ladder.g0-e0.pi.gain": 0.22})
    s = _seed("g0-e0.seed", dev)
    assert s == {"M1:ladder.g0-e0.pi.freq": 3563.0004, "M1:ladder.g0-e0.pi.gain": 0.22,
                 "M1:ladder.g0-e0.hpi.freq": 3563.0004}
    s = _seed("g0-e0.seed", _dev(q={"qubit.pi_gain": 0.21}, **{"ladder.g0-e0.pi.gain": 0.24}))
    assert s["M1:ladder.g0-e0.pi.gain"] == 0.21
    s = _seed("e0-f0.seed", _dev(q={"qubit.f_ef": 3419.6, "qubit.pi_ef_gain": 0.172}))
    assert s == {"M1:ladder.e0-f0.pi.freq": 3419.6, "M1:ladder.e0-f0.pi.gain": pytest.approx(0.17176341, rel=1e-6)}


def test_rung_seed_photon_one_and_two():
    dev = _dev(**{"ladder.g0-e0.pi.freq": 3563.0, "chi_ge": -0.31, "ladder.g0-e0.pi.gain": 0.2})
    assert _seed("g1-e1.seed", dev) == {"M1:ladder.g1-e1.pi.freq": pytest.approx(3562.69),
                                        "M1:ladder.g1-e1.pi.gain": 0.2}
    dev = _dev(**{"ladder.e0-f0.pi.freq": 3419.6, "ladder.e1-f1.pi.freq": 3419.35, "ladder.e1-f1.pi.gain": 0.17})
    assert _seed("e2-f2.seed", dev) == {"M1:ladder.e2-f2.pi.freq": pytest.approx(3419.10),
                                        "M1:ladder.e2-f2.pi.gain": 0.17}


def test_sideband_seed_is_energy_conservation_on_the_bf5_table():
    """Real-data pin: on the bf5 0.40 mA table (flux-0.40mA) the rule predicts the stored f1-g2 from f0-g1 and the
    rungs to 15 kHz and f2-g3 (calibrated 12-14, two days after the rungs below) from f1-g2 to 40 kHz (the old rule, the start-of-run offset, cannot be formed by a
    node: the old lower value is gone when the seed runs)."""
    dev = bf5_device()
    for n, tol in ((1, 0.015), (2, 0.04)):
        s = _seed(f"f{n}-g{n + 1}.seed", dev)
        assert s[f"M1:ladder.f{n}-g{n + 1}.pi.freq"] == pytest.approx(
            dev.get("M1", f"ladder.f{n}-g{n + 1}.pi.freq"), abs=tol)
    # known truth: CavityModel's sideband lines follow the same rule
    from mmlab.core.sim import CavityModel
    m = CavityModel(kerr=-0.01)
    v = m.ideal_values()["M1"]
    v["ladder.f1-g2.pi.freq"] = 0.0
    dev = Device.from_values({"q": m.ideal_values()["q"], "M1": v}, None)
    assert _seed("f1-g2.seed", dev)["M1:ladder.f1-g2.pi.freq"] == pytest.approx(m.f_sb(1), abs=1e-9)


# ---- estimators and verdicts ---------------------------------------------------------------------------------------
def _ea_rows(center, xs, ns=(1, 2, 3, 4, 5), width=0.03, ig=0.0, ie=1.0):
    """Rows that read g (ig) at the right value and drift to e away from it, faster for more pulses."""
    return np.array([ig + (ie - ig) * (1 - np.exp(-((xs - center) * n / width) ** 2)) for n in ns])


def test_ea_recentres_only_a_clean_peak_at_the_edge():
    xs = np.linspace(0.20, 0.22, 25)
    fit = C.fit_ea_node(0.0, 1.0)
    r = fit(data({"n": np.arange(5), "x": xs}, _ea_rows(0.2105, xs) + 0j))
    assert r["ok"] and r["best"] == pytest.approx(0.2105, abs=2e-4)
    r = fit(data({"n": np.arange(5), "x": xs}, _ea_rows(0.2010, xs, width=0.01) + 0j))
    v = N.Verdict.of(r)
    assert not v.ok and v.reason is N.Reason.EDGE and r["edge_only"] and C._recentre_ea(r)["center"] < 0.203
    rng = np.random.default_rng(1)
    r = fit(data({"n": np.arange(5), "x": xs}, rng.uniform(0, 1, (5, 25)) + 0j))
    assert not r["ok"] and C._recentre_ea(r) is None


def test_n1_jump_is_a_change_limit():
    """An N = 1 optimum 0.4 MHz from the stored f0-g1: CHANGE_TOO_LARGE (stop for a person), not a failed fit."""
    dev = bf5_device()
    nd = calib.graphs()["ladder"]["f0-g1.n1_map"]
    m = nd(N.view(dev, nd))
    f0 = dev.get("M1", "ladder.f0-g1.pi.freq")
    v = m.check(dict(ok=True, center=f0 + 0.4))
    assert not v.ok and v.reason is N.Reason.CHANGE_TOO_LARGE
    assert m.check(dict(ok=True, center=f0 + 0.1)).ok


def test_confusion_correction_inverts_a_known_readout():
    """Known truth: P(e) through a readout with P(e|g) 0.02, P(g|e) 0.05 comes back (as v1 bin_ss_data)."""
    pe = np.array([0.0, 0.3, 0.8, 1.0])
    conf = [0.98, 0.02, 0.05, 0.95]
    raw = 0.02 * (1 - pe) + 0.95 * pe
    assert C._confusion_pe(raw, conf) == pytest.approx(pe, abs=1e-12)
    assert C._confusion_pe(raw, None) is raw


def test_gain_to_alpha_with_the_confusion_correction():
    """Synthetic shots: vacuum parity c exp(-2 (k g)^2) read through a known confusion matrix; the corrected fit gives k
    and the contrast c, the raw one a contrast lower by P(e|e) - P(e|g)."""
    rng = np.random.default_rng(4)
    k, c, reps = 2.0, 0.97, 6000
    g = np.linspace(0, 0.6, 31)
    par = c * np.exp(-2 * (k * g) ** 2)
    pe_true = np.stack([(1 - par) / 2, (1 + par) / 2], -1)          # second pi/2 at 180: vacuum -> g; at 0: -> e
    peg, pge = 0.02, 0.05
    pe_read = peg * (1 - pe_true) + (1 - pge) * pe_true
    shots = (rng.uniform(size=(reps, *pe_read.shape)) < pe_read).astype(float) * 2 - 1 + 0j      # +1 = e, -1 = g
    herald = -np.ones_like(shots)
    d = Data(x={"alpha": g, "sign": np.array([180.0, 0.0])}, units={}, z={}, reads=["m"], report={},
             shots={"m": shots, "herald": herald, "herald_parity": herald})
    r = C.fit_parity_gain_node(0.0, k, [1 - peg, peg, pge, 1 - pge])(d)
    assert r["ok"], r["reason"]
    assert r["gain_to_alpha"] == pytest.approx(k, rel=0.02) and r["alpha_scale"] == pytest.approx(c, abs=0.02)
    raw = C.fit_parity_gain_node(0.0, k, None)(d)
    assert raw["alpha_scale"] == pytest.approx(c * (1 - pge - peg), abs=0.02)


def test_stored_chevron_c2e3v_11():
    """Real-data pin: the 0.40 mA f2-g3 chevron c2e3v.11 (autocal refused it, the old ChevronFitting rule): the node
    accepts it with f0 1996.18 MHz (stream F's pin)."""
    a = {k: np.asarray(v, float) for k, v in RUNS["c2e3v.11"]["arrays"].items()}
    r = C.fit_chevron_node(data({"freq": a["freq_sweep"], "length": a["xpts"]}, a["avgi"] + 0j))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(1996.18, abs=0.02)


@pytest.mark.parametrize("code", ["c2jw2", "c6by4", "c3ay2.11", "c76xj.11"])
def test_stored_t1_ef_runs(code):
    """Real-data pins: the 12-17 ef T1 runs (0 .. 495 us, 50 reps) through the new t1_ef estimator (two exponentials,
    the configured qubit T1). Three have a T1_ef error above 30 %: the node refuses them as SCAN_TOO_SHORT and the rule
    makes the scan longer (the node's own default is 0 .. 1000 us at 1000 reps); c76xj.11 (64.6 us, 27 %) passes."""
    run = RUNS[code]
    a = {k: np.asarray(v, float) for k, v in run["arrays"].items()}
    r = Cq.fit_t1_ef_node(run["config"]["T1_ge"])(data({"wait": a["wait"]}, a["m_I"] + 1j * a["m_Q"]))
    v = N.Verdict.of(r)
    if code == "c76xj.11":
        assert v.ok and r["T1"] == pytest.approx(64.6, rel=0.02)
        return
    assert not v.ok and v.reason is N.Reason.SCAN_TOO_SHORT, r["reason"]
    assert N.choose(v.reason, {}, Cq.t1_ef, None).name == "lengthen"


def test_t1_ef_known_truth():
    """Synthetic: f -> e with T1_ef 100 us, e -> g with T1 350 us, on the node's default scan with the noise of 1000
    reps: T1_ef within 10 %, accepted."""
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1000, 101)
    y = 0.2 + 1.0 * np.exp(-t / 100) + 0.6 * np.exp(-t / 350) + 0.01 * rng.standard_normal(t.size)
    r = Cq.fit_t1_ef_node(350.0)(data({"wait": t}, y + 0j))
    assert r["ok"], r["reason"]
    assert r["T1"] == pytest.approx(100, rel=0.1)
