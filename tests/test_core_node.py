"""mmlab/core/node.py: the node contract and the graph runner, without a board (a fake backend answers each scan with
a scripted result). The physics runs of the qubit graph are in tests/labdev/test_calib_sim.py.

What is tested: edges from the declarations and the re-run sets; reads and writes enforced (a stale declaration is
found by audit); the recovery rule chosen by reason with its own budget and the 3-try cap; a skip puts back every
value of its group; a stop leaves the passed values; reason codes from the real fitting/ checks.
"""
from __future__ import annotations

import numpy as np
import pytest

from mmlab.core import node as N
from mmlab.core.device import Device
from mmlab.core.node import Measure, Reason, Verdict, node
from mmlab.core.run import Data, Scan, analyze


# ---- a fake backend -------------------------------------------------------------------------------------------------
class Fake:
    """Values in memory; a scan is answered by its estimator on empty data (the node's fit is a script)."""

    def __init__(self, values):
        self.values = {t: dict(kv) for t, kv in values.items()}
        self.writes, self.runs = [], 0

    def device(self):
        return Device.from_values(self.values, None)

    def write(self, target, key, value):
        self.values.setdefault(target, {})[key] = value
        self.writes.append((target, key, value))

    def measure(self, nd, scan, extra):
        self.runs += 1
        r = analyze(scan, Data(x={}, units={}, z={}, shots={}, reads=[], report={}))
        return dict(r, run=self.runs)

    def record(self, nd, result, extra):
        self.runs += 1
        return self.runs


V0 = {"q": {"qubit.f_ge": 3563.0, "qubit.f_ef": 3419.6, "qubit.pi_gain": 0.2, "qubit.T1": 400.0,
            "readout.freq": 750.1}, "M1-S4": {"swap.freq": 878.8, "swap.gain": 0.3}}


def scripted(results):
    """A fit that returns the next scripted result each time it is called (the last one repeats)."""
    it = iter(results)
    last = {}

    def fit(d):
        nonlocal last
        last = next(it, last)
        return dict(last)
    return fit


def scan(fit):
    return Scan("stub", None, fit=fit)


# ---- graph ----------------------------------------------------------------------------------------------------------
@node(reads=["q:readout.*"], writes=["q:readout.freq"])
def a(dev):
    return {}


@node(reads=["q:qubit.f_ge", "q:readout.freq"], writes=["q:qubit.f_ge"])
def b(dev):
    return {}


@node(reads=["q:qubit.*"], writes=["q:qubit.pi_gain"])
def c(dev):
    return {}


@node(reads=["q:qubit.pi_gain"], writes=["q:qubit.T1"])
def d(dev):
    return {}


@node(reads=["M1-S4:swap.*"], writes=["M1-S4:swap.freq"])
def e(dev):
    return {}


def test_edges_come_from_the_declarations():
    g = N.Graph([a, b, c, d, e])
    assert g.edges == {"a": ["b"], "b": ["c"], "c": ["d"], "d": [], "e": []}
    # a wildcard write meets a wildcard read
    assert N.overlap("q:qubit.pi_*", "q:qubit.*") and N.overlap("q:qubit.*_gain", "q:qubit.pi_*")
    assert not N.overlap("q:qubit.pi_*", "q:readout.*")


def test_rerun_sets_below_a_change():
    g = N.Graph([a, b, c, d, e])
    assert g.below("b") == ["c", "d"]
    assert g.rerun(["b"]) == ["b", "c", "d"]
    assert g.rerun(["q:qubit.pi_gain"]) == ["c", "d"]          # the readers of the key and below
    assert g.rerun(["M1-S4:swap.gain"]) == ["e"]
    assert g.rerun(["q:readout.phase"]) == ["a", "b", "c", "d"]


def test_bad_declarations_are_refused():
    with pytest.raises(ValueError):
        node(reads=["qubit.f_ge"])(lambda dev: {})              # no target
    with pytest.raises(KeyError):
        node(reads=["q:qubit.f_gee"])(lambda dev: {})           # not in the schema
    with pytest.raises(ValueError):
        N.Graph([a, a])


# ---- reads and writes enforced ----------------------------------------------------------------------------------------
def test_a_read_outside_the_declaration_is_refused():
    @node(reads=["q:qubit.f_ge"], writes=["q:qubit.f_ge"])
    def sneaky(dev):
        return {"q:qubit.f_ge": dev.q.f_ge + dev.q.f_ef}          # f_ef is not declared
    with pytest.raises(N.UndeclaredRead, match="q:qubit.f_ef"):
        N.Runner([sneaky], Fake(V0), log=lambda s: None).run()


def test_a_read_in_the_check_outside_the_declaration_is_refused():
    @node(reads=["q:qubit.f_ge"], writes=["q:qubit.f_ge"])
    def sneaky(dev):
        return Measure(scan(scripted([dict(ok=True, x=1.0)])), check=lambda r: (dev.get("q", "qubit.T1"), Verdict.passed())[1])
    with pytest.raises(N.UndeclaredRead, match="q:qubit.T1"):
        N.Runner([sneaky], Fake(V0), log=lambda s: None).run()


def test_a_proposal_outside_the_writes_is_refused():
    @node(reads=["q:qubit.f_ge"], writes=["q:qubit.f_ge"])
    def greedy(dev):
        return {"q:qubit.f_ef": 3400.0}
    with pytest.raises(N.UndeclaredWrite):
        N.Runner([greedy], Fake(V0), log=lambda s: None).run()


def test_a_proposal_must_pass_the_schema():
    @node(reads=[], writes=["q:qubit.pi_gain"])
    def loud(dev):
        return {"q:qubit.pi_gain": 1.7}                      # a gain is a fraction of full scale
    with pytest.raises(ValueError):
        N.Runner([loud], Fake(V0), log=lambda s: None).run()


def test_audit_finds_a_stale_declaration():
    @node(reads=["q:qubit.f_ge", "q:qubit.T1"], writes=["q:qubit.f_ge"])
    def stale(dev):
        f = dev.q.f_ge
        return Measure(scan(scripted([])), propose=lambda r: {"q:qubit.f_ge": f})
    au = N.audit(stale, Device.from_values(V0, None))
    assert not au.ok and au.unused == ["q:qubit.T1"] and au.read == {"q:qubit.f_ge"}


# ---- verdicts and rules ---------------------------------------------------------------------------------------------
def test_verdict_reads_the_codes_of_the_fitting_checks():
    from fitting.decay import check_t1, fit_t1
    from fitting.ramsey import AUTOCAL, check_ramsey, fit_ramsey
    rng = np.random.default_rng(3)
    t = np.linspace(0, 200, 51)
    r = fit_t1(t, 1 - np.exp(-t / 215) + 0.02 * rng.standard_normal(t.size))
    why = check_t1(r, span_frac=(0.05, 0.5), max_rel_err=0.3)
    assert why.code == "scan_too_short"
    assert N.Verdict.of(dict(r, ok=False, reason=why)).reason is Reason.SCAN_TOO_SHORT
    tt = np.linspace(0, 10, 101)
    rr = fit_ramsey(tt, 0.5 + 0.4 * np.cos(2 * np.pi * 1.9 * tt) * np.exp(-tt / 20) + 0.01 * rng.standard_normal(tt.size), 1.0)
    assert N.Verdict.of(dict(rr, ok=False, reason=check_ramsey(rr, **AUTOCAL))).reason is Reason.OUT_OF_BAND
    # a failed fit (no code) is NO_FIT; a stored reason_code wins
    assert N.Verdict.of(dict(ok=False, reason="fit did not converge")).reason is Reason.NO_FIT
    assert N.Verdict.of(dict(ok=False, reason="whatever", reason_code="edge")).reason is Reason.EDGE


@pytest.mark.parametrize("reason, rule", [
    (Reason.EDGE, "recentre"), (Reason.OUT_OF_BAND, "widen"), (Reason.SCAN_TOO_SHORT, "lengthen"),
    (Reason.UNRESOLVED, "narrow"), (Reason.NOISE, "more_reps"), (Reason.NO_FIT, "more_reps"),
    (Reason.JOB_ERROR, "retry"), (Reason.NOT_CONVERGED, "restart"),
    (Reason.CHANGE_TOO_LARGE, None), (Reason.SHAPE, None), (Reason.LIMIT, None), (Reason.READOUT, None)])
def test_the_rule_is_chosen_by_reason(reason, rule):
    nd = N.Node("x", lambda dev: {}, (), (), span="span", restart_at="y")
    m = Measure(scan(scripted([])), recentre=lambda r: {"center": 1.0})
    got = N.choose(reason, {}, nd, m)
    assert (got.name if got else None) == rule


def test_each_rule_has_its_own_budget():
    nd = N.Node("x", lambda dev: {}, (), (), span="span")
    m = Measure(scan(scripted([])), recentre=lambda r: {"center": 1.0})
    assert N.choose(Reason.EDGE, {"recentre": 1}, nd, m).name == "widen"
    assert N.choose(Reason.EDGE, {"recentre": 1, "widen": 2}, nd, m) is None
    assert N.choose(Reason.EDGE, {}, N.Node("y", lambda dev: {}, (), ()), None) is None      # nothing applies


def test_an_opt_in_rule_applies_only_to_nodes_that_name_it():
    """widen_noise (NOISE after more_reps -> a wider window) is opt-in: the storage EA gain node names it, others not."""
    m = Measure(scan(scripted([])))
    plain = N.Node("x", lambda dev: {}, (), (), span="span")
    opted = N.Node("y", lambda dev: {}, (), (), span="span", extra_rules=("widen_noise",))
    assert N.choose(Reason.NOISE, {}, opted, m).name == "more_reps"
    assert N.choose(Reason.NOISE, {"more_reps": 1}, opted, m).name == "widen_noise"
    assert N.choose(Reason.NOISE, {"more_reps": 1, "widen_noise": 1}, opted, m) is None
    assert N.choose(Reason.NOISE, {"more_reps": 1}, plain, m) is None
    assert node(span="span", extra_rules=["widen_noise"])(lambda dev: {}).with_(a=1).extra_rules == ("widen_noise",)


# ---- the runner -----------------------------------------------------------------------------------------------------
def spec_node(results, writes=("q:qubit.f_ge",), name="spec", group="", skippable=False, limit=None):
    """A spectroscopy-like node: its fit is scripted; it proposes f_ge = the result's freq."""
    fit = scripted(results)

    def fn(dev, center=None, span=10.0, reps=100):
        old = dev.q.f_ge
        def check(r):
            v = Verdict.of(r)
            return v if not v.ok or limit is None else N.within("f_ge", old, r["freq"], max_abs=limit)
        return Measure(scan(fit), check=check, propose=lambda r: {w: r["freq"] for w in writes},
                       recentre=lambda r: {"center": r["freq"]} if np.isfinite(r.get("freq", np.nan)) else None)
    return N.Node(name, fn, ("q:qubit.f_ge",), tuple(writes), group, skippable, "span", "reps")


def test_edge_recentres_then_widens_and_repeats_at_normal_settings():
    edge = dict(ok=False, reason="centre at the edge", reason_code="edge", freq=3570.0)
    good = dict(ok=True, freq=3566.0)
    be = Fake(V0)
    r = N.Runner([spec_node([edge, edge, good, good])], be, log=lambda s: None)
    rep = r.run()
    at = rep["nodes"][0]["attempts"]
    assert [x["rule"] for x in at] == ["", "recentre 1", "widen 1", "repeat at normal settings"]
    assert at[1]["params"]["center"] == 3570.0 and at[2]["params"]["span"] == 30.0 and at[3]["params"]["span"] == 10.0
    assert rep["ok"] and be.values["q"]["qubit.f_ge"] == 3566.0


def test_noise_gets_more_reps_once():
    noisy = dict(ok=False, reason="low signal-to-noise", reason_code="noise")
    rep = N.Runner([spec_node([noisy, dict(ok=True, freq=3563.1)])], Fake(V0), log=lambda s: None).run()
    at = rep["nodes"][0]["attempts"]
    assert at[1]["rule"] == "more_reps 1" and at[1]["params"]["reps"] == 300 and rep["ok"]
    rep = N.Runner([spec_node([noisy])], Fake(V0), log=lambda s: None).run()
    assert len(rep["nodes"][0]["attempts"]) == 2 and rep["stopped"] == "spec"


def test_at_most_three_recoveries_per_node():
    edge = dict(ok=False, reason="edge", reason_code="edge", freq=3570.0)
    rep = N.Runner([spec_node([edge] * 10)], Fake(V0), log=lambda s: None).run()
    assert len(rep["nodes"][0]["attempts"]) == 4                # the first try + 3 recoveries
    rep = N.Runner([spec_node([edge] * 10)], Fake(V0), max_tries=1, log=lambda s: None).run()
    assert len(rep["nodes"][0]["attempts"]) == 2


def test_a_change_too_large_stops_and_keeps_the_passed_values():
    be = Fake(V0)
    first = spec_node([dict(ok=True, freq=3563.2)], name="first")
    jump = spec_node([dict(ok=True, freq=3610.0)], name="jump", limit=40.0)
    after = spec_node([dict(ok=True, freq=3563.3)], name="after")
    rep = N.Runner([first, jump, after], be, log=lambda s: None).run()
    assert rep["stopped"] == "jump" and not rep["ok"]
    st = {n["node"]: n["status"] for n in rep["nodes"]}
    assert st == {"first": "ok", "jump": "failed", "after": "not run"}
    assert be.values["q"]["qubit.f_ge"] == 3563.2 and rep["nodes"][1]["attempts"][0]["reason"] == "change_too_large"


def test_a_skip_puts_back_every_value_of_its_group():
    be = Fake(V0)
    w1 = N.Node("S4.freq", lambda dev: {"M1-S4:swap.freq": 879.0}, ("M1-S4:swap.freq",), ("M1-S4:swap.freq",), "S4", True)
    w2 = N.Node("S4.gain", lambda dev: {"M1-S4:swap.gain": 0.31}, ("M1-S4:swap.gain",), ("M1-S4:swap.gain",), "S4", True)
    bad = N.Node("S4.conv", lambda dev: Measure(scan(scripted([dict(ok=False, reason="no", reason_code="shape")]))),
                 ("M1-S4:swap.*",), (), "S4", True)
    after = N.Node("S4.extra", lambda dev: {"M1-S4:swap.gain": 0.5}, (), ("M1-S4:swap.gain",), "S4", True)
    other = spec_node([dict(ok=True, freq=3563.4)], name="other")
    rep = N.Runner([w1, w2, bad, after, other], be, log=lambda s: None).run()
    assert be.values["M1-S4"] == {"swap.freq": 878.8, "swap.gain": 0.3}        # both writes put back
    assert rep["skipped_groups"] == ["S4"] and rep["ok"]
    st = {n["node"]: n["status"] for n in rep["nodes"]}
    assert st["S4.conv"] == "skipped" and st["S4.extra"] == "skipped" and st["other"] == "ok"
    assert be.values["q"]["qubit.f_ge"] == 3563.4


def test_not_converged_restarts_at_the_named_node_once():
    calls = []

    def fine(dev):
        calls.append("fine")
        return {"M1-S4:swap.freq": 879.0}
    conv = scripted([dict(ok=False, reason="not converged", reason_code="not_converged"), dict(ok=True)])
    n1 = N.Node("fine", fine, (), ("M1-S4:swap.freq",))
    n2 = N.Node("conv", lambda dev: Measure(scan(conv)), ("M1-S4:swap.*",), (), restart_at="fine")
    rep = N.Runner([n1, n2], Fake(V0), log=lambda s: None).run()
    assert calls == ["fine", "fine"] and rep["ok"]


def test_not_converged_writes_its_values_and_restarts_once_per_restart_node():
    """A NOT_CONVERGED step moved the value: it is written before the run goes back to the restart node (the storage
    convergence of mmlab/calib/storage.py). Two nodes that restart at the same node share one extra round."""
    calls = []

    def fine(dev):
        calls.append("fine")
        return {}
    g = scripted([dict(ok=False, reason="not converged", reason_code="not_converged", gain=0.31),
                  dict(ok=False, reason="not converged", reason_code="not_converged", gain=0.32)])
    f = scripted([dict(ok=False, reason="not converged", reason_code="not_converged", freq=878.9)])
    n1 = N.Node("fine", fine, (), ())
    n2 = N.Node("gain", lambda dev: Measure(scan(g), propose=lambda r: {"M1-S4:swap.gain": r["gain"]}),
                ("M1-S4:swap.gain",), ("M1-S4:swap.gain",), restart_at="fine")
    n3 = N.Node("freq", lambda dev: Measure(scan(f), propose=lambda r: {"M1-S4:swap.freq": r["freq"]}),
                ("M1-S4:swap.freq",), ("M1-S4:swap.freq",), restart_at="fine")
    be = Fake(V0)
    rep = N.Runner([n1, n2, n3], be, log=lambda s: None).run()
    assert calls == ["fine", "fine"]                     # one extra round, shared by both nodes
    assert ("M1-S4", "swap.gain", 0.31) in be.writes and ("M1-S4", "swap.gain", 0.32) in be.writes
    assert not rep["ok"] and rep["stopped"] == "gain"     # still not converged after the extra round: stop


def test_values_written_by_not_converged_are_put_back_by_a_skip():
    """A skippable group whose convergence still fails after the extra round: the skip puts back every value of the
    group, also those that the NOT_CONVERGED steps wrote before their restart."""
    def fine(dev):
        return {"M1-S4:swap.freq": 878.85}
    g = scripted([dict(ok=False, reason="not converged", reason_code="not_converged", gain=0.31),
                  dict(ok=False, reason="not converged", reason_code="not_converged", gain=0.32)])
    grp = dict(group="M1-S4", skippable=True)
    n1 = N.Node("fine", fine, (), ("M1-S4:swap.freq",), **grp)
    n2 = N.Node("gain", lambda dev: Measure(scan(g), propose=lambda r: {"M1-S4:swap.gain": r["gain"]}),
                ("M1-S4:swap.gain",), ("M1-S4:swap.gain",), restart_at="fine", **grp)
    be = Fake(V0)
    rep = N.Runner([n1, n2], be, log=lambda s: None).run()
    assert rep["ok"] and rep["skipped_groups"] == ["M1-S4"]
    assert ("M1-S4", "swap.gain", 0.31) in be.writes and ("M1-S4", "swap.gain", 0.32) in be.writes
    assert be.values["M1-S4"] == V0["M1-S4"]               # none of the mode's writes remain


def test_a_job_error_is_retried_once():
    def boom(d):
        raise RuntimeError("board gone")
    seq = iter([boom, scripted([dict(ok=True, freq=3563.5)])])

    def fn(dev, span=1.0, reps=10):
        return Measure(scan(next(seq)), propose=lambda r: {"q:qubit.f_ge": r["freq"]})

    class Flaky(Fake):
        def measure(self, nd, scan, extra):
            if self.runs == 0:
                self.runs += 1
                raise RuntimeError("board gone")
            return super().measure(nd, scan, extra)
    be = Flaky(V0)
    rep = N.Runner([N.Node("n", fn, ("q:qubit.f_ge",), ("q:qubit.f_ge",))], be, log=lambda s: None).run()
    at = rep["nodes"][0]["attempts"]
    assert at[0]["reason"] == "job_error" and at[1]["rule"] == "retry 1" and rep["ok"]


def test_only_the_rerun_set_runs():
    be = Fake(V0)
    ran = []

    def mk(name, reads, writes):
        def fn(dev):
            ran.append(name)
            return {}
        return N.Node(name, fn, reads, writes)
    g = N.Graph([mk("a", ("q:readout.*",), ("q:readout.freq",)), mk("b", ("q:readout.freq",), ("q:qubit.f_ge",)),
                 mk("c", ("q:qubit.T1",), ("q:qubit.T1",))])
    N.Runner(g, be, log=lambda s: None).run(only=g.rerun(["q:readout.freq"]))
    assert ran == ["a", "b"]


def test_the_view_iterates_only_the_declared_keys():
    """keys(), values() and items() of a target in the view work and give only the declared keys; taking a value
    counts as a read; an undeclared key is still refused."""
    nd = N.Node("x", lambda dev: {}, ("q:qubit.f_*",), ())
    log: set = set()
    dev = N.view(Device.from_values(V0, None), nd, log)
    q = dev.values["q"]
    assert sorted(q.keys()) == ["qubit.f_ef", "qubit.f_ge"] and sorted(q.values()) == [3419.6, 3563.0]
    assert dict(q.items()) == {"qubit.f_ge": 3563.0, "qubit.f_ef": 3419.6} and len(q) == 2
    assert log == {"q:qubit.f_ge", "q:qubit.f_ef"}
    with pytest.raises(N.UndeclaredRead):
        q["qubit.pi_gain"]
    assert list(dev.values["M1-S4"].items()) == []           # a target with no declared key shows nothing


def test_two_skipped_groups_are_both_put_back():
    """A second skip after a first one (the journal holds the first undo) puts back its own group only."""
    be = Fake(V0)
    fail = lambda dev: Measure(scan(scripted([dict(ok=False, reason="no", reason_code="shape")])))
    nodes = [N.Node("S4.w", lambda dev: {"M1-S4:swap.freq": 879.0}, (), ("M1-S4:swap.freq",), "S4", True),
             N.Node("S4.bad", fail, (), (), "S4", True),
             N.Node("q.w", lambda dev: {"q:qubit.T1": 410.0}, (), ("q:qubit.T1",), "Q", True),
             N.Node("q.bad", fail, (), (), "Q", True)]
    rep = N.Runner(nodes, be, log=lambda s: None).run()
    assert rep["skipped_groups"] == ["S4", "Q"]
    assert be.values["M1-S4"]["swap.freq"] == 878.8 and be.values["q"]["qubit.T1"] == 400.0


def test_change_limits():
    assert N.within("f", 1.0, 1.5, max_abs=1.0).ok
    v = N.within("f", 1.0, 3.0, max_rel=0.5)
    assert not v.ok and v.reason is Reason.CHANGE_TOO_LARGE and "50 %" in v.text
    assert N.within("f", None, 3.0, max_abs=0.1).ok                  # no old value: passes
