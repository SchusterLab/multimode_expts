"""The calibration nodes of mmlab/calib (readout and qubit phases) without a board: every node's declared reads are
exactly what it reads on the bf5 configuration (flux-0.40mA through the native map), and the graph has the edges of
the autocal order. The physics runs (sim board, known truth) are in tests/labdev/test_calib_sim.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmlab import legacy
from mmlab.calib import graphs, qubit as C
from mmlab.core import node as N
from mmlab.core.device import Device

FIX = Path(__file__).resolve().parent / "data" / "labdev_config" / "bf5-flux-0.40mA.json"


def bf5_device() -> Device:
    fx = json.loads(FIX.read_text())
    mm: dict = {}
    for k, v in fx["values"][""].items():
        if k.startswith("mm."):
            node = mm
            *path, last = k[3:].split(".")
            for x in path:
                node = node.setdefault(x, {})
            node[last] = v
    return Device.from_values(legacy.values_from_mm(mm), fx["mm_hw"])


ALL = [n for nodes in C.phases(res_spec=True).values() for n in nodes]


@pytest.mark.parametrize("nd", ALL, ids=[n.name for n in ALL])
def test_each_node_reads_exactly_what_it_declares(nd):
    au = N.audit(nd, bf5_device())
    assert au.ok, f"{nd.name}: declared but not read {au.unused}; pulse keys not declared {au.undeclared}"
    assert au.pulses <= {k for k in au.read} | au.pulses and all(nd.reads_key(k) for k in au.pulses)


def test_a_stale_declaration_fails_the_audit():
    """Mutation: one more declared key (as when a node stops reading it) is found."""
    nd = C.ge_ramsey.variant("ge_ramsey", reads=[*C.ge_ramsey.reads, "q:qubit.T1"])
    au = N.audit(nd, bf5_device())
    assert au.unused == ["q:qubit.T1"]


def test_an_undeclared_read_is_refused():
    nd = C.ge_ramsey_fine.variant("ge_ramsey_fine", reads=[k for k in C.ge_ramsey_fine.reads
                                                             if k != "q:active_reset.settle"])
    with pytest.raises(N.UndeclaredRead, match="active_reset.settle"):
        N.audit(nd, bf5_device())


def test_the_qubit_graph_follows_the_autocal_order():
    g = graphs()["qubit"]
    e = g.edges
    assert "ge_ramsey" in e["ge_spec"] and "ge_amprabi" in e["ge_ramsey"]
    assert {"ge_ramsey_fine", "t1_ge", "echo", "ef_spec", "single_shot_final", "active_reset"} <= set(e["ge_amprabi"])
    assert "ef_amprabi" in e["ef_ramsey"] and "active_reset" in e["ef_amprabi"]
    # what a new pi_ef gain makes run again, and what it does not
    assert g.below("ef_amprabi") == ["ef_ramsey_fine", "t1_ef", "active_reset"]
    # a new pi_ef gain: the nodes that play pi_ef (the active resets of the fine ge Ramsey and the ef Ramsey, the ef
    # T1) and all below them; the amplitude Rabis sweep their own gain, so they do not read it
    re = g.rerun(["q:qubit.pi_ef_gain"])
    assert re[0] == "ge_ramsey_fine" and {"ef_ramsey", "t1_ef", "active_reset"} <= set(re)
    assert not {"ge_spec", "ge_ramsey", "ge_amprabi"} & set(re)
    assert g.rerun(["q:qubit.T1"]) == ["t1_ef"]             # the ef T1 fit holds the qubit T1 fixed
    assert graphs()["readout"].edges == {"readout": []}


def test_decay_scan_too_short_is_refused():
    """The SCAN_TOO_SHORT rule on stored data shape: T1 215 us on a 200 us scan (c5g5v) is not accepted, and its
    reason is SCAN_TOO_SHORT, so the rule makes the scan longer; the same decay on a 1000 us scan passes."""
    import numpy as np

    from mmlab.core.run import Data
    rng = np.random.default_rng(5)
    for span, ok in ((200.0, False), (1000.0, True)):
        t = np.linspace(0, span, 51)
        z = (1 - np.exp(-t / 215.0)) * 10 + 0.3 * rng.standard_normal(t.size) + 0j
        r = C.fit_decay_node(Data(x={"wait": t}, units={}, z={"m": z}, shots={}, reads=["m"], report={}))
        v = N.Verdict.of(r)
        assert v.ok is ok, r["reason"]
        if not ok:
            assert v.reason is N.Reason.SCAN_TOO_SHORT
            assert N.choose(v.reason, {}, C.t1_ge, None).name == "lengthen"


def test_c5g5v_is_scan_too_short():
    """Real-data pin: bf5 run c5g5v (T1, 2026-12-11; tests/data/trust_rules/runs.json): T1 215 +- 110 us on a 200 us
    scan. The old autocal check passed it; the node refuses it as SCAN_TOO_SHORT."""
    import numpy as np

    from mmlab.core.run import Data
    fx = json.loads((Path(__file__).resolve().parent / "data" / "trust_rules" / "runs.json").read_text())
    run = next(r for r in fx["runs"] if r["code"] == "c5g5v")
    x, y = np.asarray(run["arrays"]["xpts"], float), np.asarray(run["arrays"]["avgi"], float)
    r = C.fit_decay_node(Data(x={"wait": x}, units={}, z={"m": y + 0j}, shots={}, reads=["m"], report={}))
    assert r["T1"] == pytest.approx(215, rel=0.05) and float(np.ptp(x)) < 2 * r["T1"]
    v = N.Verdict.of(r)
    assert not v.ok and v.reason is N.Reason.SCAN_TOO_SHORT
    # the old autocal limits (no error limit, T1 up to 3 scans) pass it
    from fitting.decay import check_t1, fit_t1
    old = fit_t1(x, y, drop_last=True)
    assert old["ok"] and check_t1(old, max_rel_err=None) == ""


def test_no_node_takes_a_timing_from_t1_ef():
    """q:qubit.T1_ef is an indicative value (docs/labdev/nodes.md: the one-exponential ef T1 mixes the slow e decay
    in): no node reads it."""
    assert not [n.name for n in ALL if n.reads_key("q:qubit.T1_ef")]
