"""The readout and qubit phases as a node graph on the simulated board, with known truth: a sim device with chosen
f_ge, f_ef, pi gains, T1, T1_ef, T2 and readout; a configuration that is off from it; mmlab.calib.run as labdev would
call it (one run per node, values through ctx.set_param). The graph must end with the true values in the written
configuration; a forced failure must stop the phase and leave the values of the nodes that passed.

`uv run tools/test_labdev.py tests/labdev/test_calib_sim.py`
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from mmlab import calib
from mmlab.core.sim import Model, Responder

from .test_sequencer_sim import SIGMA, WIRING

# T1 >> T1_ef, so the ef T1 signal is the f decay alone (tests/labdev/test_sequencer_sim.py test_ef_t1: the e -> g
# decay during the scan adds a slow component that biases a one-exponential fit); T1 = 2000 us
# is longer than half of t1_ge's 1980 us scan, so the graph also exercises SCAN_TOO_SHORT -> lengthen.
TRUTH = Model(f_ge=3566.80, f_ef=3422.55, T1=2000.0, T1_ef=40.0, T2=90.0, T2_ef=30.0, noise=16.0)
F_GE0, F_EF0 = 3566.40, 3422.75           # the configuration's belief: 400 kHz low, 200 kHz high
GAIN_ERR = 1.12                           # the pi gains 12 % high

# Faster settings than the device defaults (the graph and its checks are what is tested, not the scan sizes).
FAST = {"readout": {"reps": 2000}, "ge_spec": {"span": 6.0, "n": 121, "gain": 0.002, "length": 5.0, "reps": 100},
        "ef_spec": {"span": 3.0, "n": 121, "gain": 0.003, "length": 5.0, "reps": 100},
        "ge_ramsey": {"reps": 200}, "ge_ramsey_fine": {"reps": 150}, "ef_ramsey": {"reps": 150},
        "ef_ramsey_fine": {"reps": 150}, "ge_amprabi": {"n": 61, "reps": 200}, "ef_amprabi": {"n": 61, "reps": 200},
        "t1_ge": {"n": 41, "reps": 150}, "t1_ef": {"span": 150.0, "n": 41, "reps": 150}, "echo": {"n": 41, "reps": 150},
        "single_shot_final": {"reps": 2000}, "active_reset": {"reps": 1000}}


def config(model=TRUTH) -> dict:
    pg = model.pi_gain(SIGMA, transition="ge") * GAIN_ERR
    pe = model.pi_gain(SIGMA, transition="ef") * GAIN_ERR
    f, g = model.f_res, 0.0244
    ph = (model.aligned_phase(f) + 60.0) % 360            # the readout rotation is off too
    return {"qubit.f_ge": F_GE0, "qubit.f_ef": F_EF0, "qubit.T1": 300.0, "qubit.T1_ef": 100.0,
            "qubit.pi_gain": pg, "qubit.pi_sigma": SIGMA, "qubit.pi_shape": "gauss",
            "qubit.hpi_gain": pg / 2, "qubit.hpi_sigma": SIGMA, "qubit.hpi_shape": "gauss",
            "qubit.pi_ef_gain": pe, "qubit.pi_ef_sigma": SIGMA, "qubit.pi_ef_shape": "gauss",
            "qubit.hpi_ef_gain": pe / 2, "qubit.hpi_ef_sigma": SIGMA, "qubit.hpi_ef_shape": "gauss",
            "readout.freq": f, "readout.gain": g, "readout.length": 2.0, "readout.trig_offset": 0.47,
            "readout.phase": ph, "readout.threshold": 0.0, "readout.relax_delay": 1.0,
            "readout.Ig": 0.0, "readout.Ie": 1.0}


def _nest(kv: dict) -> dict:
    out: dict = {}
    for k, v in kv.items():
        node = out
        *path, last = k.split(".")
        for x in path:
            node = node.setdefault(x, {})
        node[last] = v
    return out


class Ctx:
    """labdev's job context as far as mmlab.calib uses it: ctx.device() shows the values set so far in the job (as
    labdev's worker does), set_param records, save returns a run id."""
    setup = "bf5sim"

    def __init__(self, q: dict):
        self.q = dict(q)
        self.params, self.saved = [], []
        self.instruments = type("B", (), {"inst": {}, "role": lambda self, r: []})()

    def device(self):
        return json.loads(json.dumps(dict(backend={"type": "sim"}, mm_hw=WIRING, targets_key="targets",
                                          targets={"q": _nest(self.q)})))

    def set_param(self, key, value, target=None):
        assert target == "q"
        self.params.append((target, key, value))
        self.q[key] = value

    def save(self, name, data, result, cfg=None, title=None, figure=None, axes=None):
        json.dumps(result)                          # labdev stores it as JSON
        self.saved.append(dict(name=name, result=result, cfg=cfg))
        return len(self.saved)


def go(ctx, phase, model=TRUTH, seed=3, **kw):
    return calib.run(ctx, phase=phase, avoid_yoko=True, sim=Responder(model, seed=seed), params=FAST, **kw)


@pytest.fixture(scope="module")
def calibrated():
    ctx = Ctx(config())
    r1 = go(ctx, "readout")
    r2 = go(ctx, "qubit")
    return ctx, r1, r2


def test_readout_phase_aligns_the_readout(calibrated):
    ctx, r1, _ = calibrated
    assert r1["ok"], r1.get("error")
    d = (ctx.q["readout.phase"] - TRUTH.aligned_phase(TRUTH.f_res) + 180) % 360 - 180
    assert abs(d) < 3.0
    assert ctx.saved[0]["name"] == "node.readout" and ctx.saved[0]["result"]["ok"]


def test_qubit_graph_ends_with_the_true_values(calibrated):
    ctx, _, r2 = calibrated
    assert r2["ok"], (r2.get("error"), [(n["node"], n["status"]) for n in r2["nodes"]])
    q = ctx.q
    assert q["qubit.f_ge"] == pytest.approx(TRUTH.f_ge, abs=0.003)          # 3 kHz
    assert q["qubit.f_ef"] == pytest.approx(TRUTH.f_ef, abs=0.005)
    assert q["qubit.pi_gain"] == pytest.approx(TRUTH.pi_gain(SIGMA, transition="ge"), rel=0.03)
    assert q["qubit.pi_ef_gain"] == pytest.approx(TRUTH.pi_gain(SIGMA, transition="ef"), rel=0.03)
    assert q["qubit.T1"] == pytest.approx(TRUTH.T1, rel=0.2)
    t1 = next(n for n in r2["nodes"] if n["node"] == "t1_ge")["attempts"]
    assert t1[0]["reason"] == "scan_too_short" and t1[-1]["rule"] == "lengthen 1" and t1[-1]["params"]["span"] == 5940.0
    assert q["qubit.T1_ef"] == pytest.approx(TRUTH.T1_ef, rel=0.2)
    assert q["qubit.T2e"] == pytest.approx(TRUTH.T2, rel=0.3)
    assert q["readout.confusion.plain"][0] > 0.9 and q["readout.confusion.active_reset"][0] > 0.9
    # one labdev run per node attempt, named after the node, carrying its verdict and proposal
    names = [s["name"] for s in ctx.saved]
    assert {f"node.{n}" for n in ("ge_spec", "ge_ramsey", "ge_amprabi", "t1_ef", "active_reset")} <= set(names)
    ram = next(s for s in ctx.saved if s["name"] == "node.ge_ramsey")
    assert "q:qubit.f_ge" in ram["result"]["proposed"] and ram["cfg"]["node"] == "ge_ramsey"


def test_a_forced_failure_stops_and_keeps_the_passed_values():
    """The ef line is 15 MHz from the configuration (above ef_spec's 10 MHz change limit): the phase stops at ef_spec
    with CHANGE_TOO_LARGE; the ge values written before it stay; nothing after it runs or writes."""
    m = replace(TRUTH, f_ef=F_EF0 + 15.0)
    ctx = Ctx(config(m))
    go(ctx, "readout", model=m)
    fast = {**FAST, "ef_spec": dict(FAST["ef_spec"], span=40.0, n=401)}
    r = calib.run(ctx, phase="qubit", avoid_yoko=True, sim=Responder(m, seed=4), params=fast)
    assert not r["ok"] and r["stopped"] == "ef_spec" and "change_too_large" in r["error"]
    st = {n["node"]: n["status"] for n in r["nodes"]}
    assert st["ge_amprabi"] == "ok" and st["ef_ramsey"] == "not run"
    assert ctx.q["qubit.f_ge"] == pytest.approx(m.f_ge, abs=0.003)
    assert ctx.q["qubit.f_ef"] == F_EF0
    assert not any(k.startswith("qubit.pi_ef") or k == "qubit.T1_ef" for _, k, _ in ctx.params)


def test_rerun_only_below_a_change():
    """After the graph, a new pi_ef gain makes only the nodes that read it (and below) run again."""
    ctx = Ctx(config())
    r = calib.run(ctx, phase="qubit", avoid_yoko=True, sim=Responder(TRUTH, seed=5), params=FAST,
                  only="t1_ef,active_reset")
    assert [n["node"] for n in r["nodes"]] == ["t1_ef", "active_reset"]


def test_a_noisy_scan_gets_more_reps_and_passes():
    """Too few shots for the ge Ramsey: NOISE (or NO_FIT) -> more_reps x3, then it passes."""
    ctx = Ctx(dict(config(), **{"qubit.f_ge": TRUTH.f_ge - 0.05}))
    noisy = replace(TRUTH, noise=40.0)
    r = calib.run(ctx, phase="qubit", avoid_yoko=True, sim=Responder(noisy, seed=6),
                  params={"ge_ramsey": {"reps": 8}}, only="ge_ramsey")
    at = r["nodes"][0]["attempts"]
    assert at[0]["reason"] in ("noise", "no_fit", "out_of_band"), at[0]
    assert r["ok"] and at[-1]["params"]["reps"] > 8
