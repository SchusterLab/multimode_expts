"""The ladder and manipulate phases as node graphs on the simulated board, with known truth: mmlab.core.sim's
CavityModel (qutrit x Fock: chi, Kerr, sideband, displacement, photon loss), a configuration made from its ideal
values (CavityModel.ideal_values) with the ladder and M1 values spoiled, and mmlab.calib.run as labdev would call it
(one run per node, values through ctx.set_param). The graphs must end with the model's numbers; a forced failure must
stop the phase and keep the values of the nodes that passed.

`uv run tools/test_labdev.py -n 4 tests/labdev/test_calib_m1_sim.py`
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from mmlab import calib
from mmlab.core.sim import CavityModel, Responder

from .test_sequencer_sim import WIRING

TRUTH = CavityModel(T1=300.0, T1_ef=150.0, T2=200.0, T2_ef=60.0, T1_m=1000.0, noise=20.0, n_max=3)
IDEAL = TRUTH.ideal_values()
M = IDEAL["M1"]

# What the configuration believes before the run: every value a node writes is off from the model.
SPOIL = {
    "chi_ge": TRUTH.chi_ge + 0.06,                                     # g1-e1 seeds 60 kHz off: its Ramsey corrects it
    "chi_ef": TRUTH.chi_ef - 0.05,
    "ladder.g0-e0.pi.gain": 1.06 * M["ladder.g0-e0.pi.gain"],          # within the 10 % seed rule: kept, then fixed
    "ladder.g0-e0.hpi.gain": 1.05 * M["ladder.g0-e0.hpi.gain"],
    "ladder.e0-f0.pi.gain": 0.95 * M["ladder.e0-f0.pi.gain"],
    "ladder.e0-f0.pi.freq": TRUTH.f_ef + 0.4,                          # the seed puts f_ef back (rest frame)
    "ladder.f0-g1.pi.freq": TRUTH.f_sb(0) + 0.15,
    "ladder.f0-g1.pi.length": 0.85 * M["ladder.f0-g1.pi.length"],
    "ladder.f1-g2.pi.freq": TRUTH.f_sb(1) - 0.7,                       # the seed (energy conservation) fixes it
    "ladder.f1-g2.pi.length": 1.15 * M["ladder.f1-g2.pi.length"],
    "freq": TRUTH.f_m - 0.12,
    "gain_to_alpha": 1.08 * M["gain_to_alpha"],
    "revival_time": 1.15 * M["revival_time"],
    "alpha_scale": 0.95,
}

# Smaller scans than the device defaults (the graph, the checks and the rules are under test, not the scan sizes).
F_SB0, F_SB1 = TRUTH.f_sb(0), TRUTH.f_sb(1)
FAST = {
    **{f"{tr}.ramsey": {"reps": 150, "step": 0.08, "n": 61, "detuning": 0.3} for tr in ("g0-e0", "e0-f0", "g1-e1",
                                                                                         "e1-f1")},
    **{f"{tr}.amprabi": {"reps": 150, "n": 41, "step": 0.0244} for tr in ("g0-e0", "e0-f0", "g1-e1", "e1-f1")},
    **{f"{tr}.ea_pi_gain": {"reps": 120, "n": 21, "n_max": 5} for tr in ("g0-e0", "e0-f0", "g1-e1", "e1-f1")},
    "g0-e0.ea_hpi_gain": {"reps": 120, "n": 21, "n_max": 5},
    "f0-g1.qspec": {"center": F_SB0 + 0.4, "span": 4.0, "npts": 81, "gain": 0.02, "length": 3.0, "reps": 120},
    **{f"{sb}.chevron": {"offset": 0.0, "width": 3.0, "nf": 13, "start": 0.0075, "step": 0.0625, "nl": 49, "reps": 200}
       for sb in ("f0-g1", "f1-g2")},
    **{f"{sb}.lenrabi": {"reps": 150} for sb in ("f0-g1", "f1-g2")},
    **{f"{sb}.ea_freq": {"reps": 120, "npts": 31, "n_max": 7, "n_step": 3} for sb in ("f0-g1", "f1-g2")},
    **{f"{sb}.n1_map": {"reps": 150, "npts": 31} for sb in ("f0-g1", "f1-g2")},
    **{f"{sb}.lenrabi_final": {"reps": 150, "npts": 61, "span_pi": 3.0} for sb in ("f0-g1", "f1-g2")},
    "revival_time": {"step": 0.03, "n": 100, "reps": 200},
    "parity_freq": {"span": 8.0, "step": 0.2, "gain": None, "sigma": 0.3, "reps": 400},
    "cavity_ramsey": {"step": 0.04, "n": 101, "detuning": 1.0, "alpha": 0.6, "reps": 300},
    "single_shot_ar": {"reps": 1500},
    "gain_to_alpha": {"reps": 2000},                                   # the device grid: VACUUM_AUTOCAL needs it
}


def config(model=TRUTH, **extra) -> dict:
    v = model.ideal_values()
    v["M1"].update(SPOIL)
    v["M1"].update(extra)
    return v


def _nest(kv: dict) -> dict:
    out: dict = {}
    for k, val in kv.items():
        node = out
        *path, last = k.split(".")
        for x in path:
            node = node.setdefault(x, {})
        node[last] = val
    return out


class Ctx:
    """labdev's job context as far as mmlab.calib uses it: ctx.device() shows the values set so far in the job,
    set_param records, save returns a run id."""
    setup = "bf5sim"

    def __init__(self, values: dict):
        self.v = {t: dict(kv) for t, kv in values.items()}
        self.params, self.saved = [], []

    def device(self):
        return json.loads(json.dumps(dict(backend={"type": "sim"}, mm_hw=WIRING, targets_key="targets",
                                          targets={t: _nest(kv) for t, kv in self.v.items()})))

    def set_param(self, key, value, target=None):
        self.params.append((target, key, value))
        self.v.setdefault(target, {})[key] = value

    def save(self, name, data, result, cfg=None, title=None, figure=None, axes=None):
        json.dumps(result)
        self.saved.append(dict(name=name, result=result, cfg=cfg))
        return len(self.saved)


def go(ctx, phase, model=TRUTH, seed=3, params=None, **kw):
    """The parity frequency node's `gain: None` means: give `alpha` instead (the sim's displacement scale)."""
    pr = {k: dict(v) for k, v in (params or FAST).items()}
    if "parity_freq" in pr and pr["parity_freq"].get("gain", 0) is None:
        pr["parity_freq"]["gain"] = 1.0 * model.gain_to_alpha(0.05) and 1.0 / model.gain_to_alpha(0.3)
    return calib.run(ctx, phase=phase, avoid_yoko=True, sim=Responder(model, seed=seed), params=pr, **kw)


def m1(ctx, k):
    return ctx.v["M1"][k]


@pytest.fixture(scope="module")
def ladder():
    ctx = Ctx(config())
    return ctx, go(ctx, "ladder")


def test_ladder_ends_with_the_model_values(ladder):
    ctx, r = ladder
    assert r["ok"], (r.get("error"), [(n["node"], n["status"], n["attempts"][-1]["text"]) for n in r["nodes"]
                                      if n["status"] != "ok"])
    for n in (0, 1):
        assert m1(ctx, f"ladder.g{n}-e{n}.pi.freq") == pytest.approx(TRUTH.f_ge_n(n), abs=0.008)
        assert m1(ctx, f"ladder.e{n}-f{n}.pi.freq") == pytest.approx(TRUTH.f_ef_n(n), abs=0.008)
        assert m1(ctx, f"ladder.g{n}-e{n}.pi.gain") == pytest.approx(M[f"ladder.g{n}-e{n}.pi.gain"], rel=0.02)
        assert m1(ctx, f"ladder.e{n}-f{n}.pi.gain") == pytest.approx(M[f"ladder.e{n}-f{n}.pi.gain"], rel=0.02)
        assert m1(ctx, f"ladder.f{n}-g{n + 1}.pi.freq") == pytest.approx(TRUTH.f_sb(n), abs=0.02)
        assert m1(ctx, f"ladder.f{n}-g{n + 1}.pi.length") == pytest.approx(M[f"ladder.f{n}-g{n + 1}.pi.length"],
                                                                          abs=0.02)
    assert m1(ctx, "ladder.g0-e0.hpi.gain") == pytest.approx(M["ladder.g0-e0.hpi.gain"], rel=0.02)
    assert m1(ctx, "chi_ge") == pytest.approx(TRUTH.chi_ge, abs=0.01)       # stored 60 kHz off; the Ramsey measures it
    assert m1(ctx, "chi_ef") == pytest.approx(TRUTH.chi_ef, abs=0.01)
    assert m1(ctx, "ladder.g0-e0.hpi.freq") == m1(ctx, "ladder.g0-e0.pi.freq")      # follows the pi frequency
    # f0-g1 also goes to the M1 row of the v1 swap table; f1-g2 does not
    assert m1(ctx, "swap.freq") == m1(ctx, "ladder.f0-g1.pi.freq")
    assert m1(ctx, "swap.pi") == m1(ctx, "ladder.f0-g1.pi.length")
    # the seeds: no scan, a record each
    seeds = [s for s in ctx.saved if s["name"].endswith(".seed")]
    assert {s["name"] for s in seeds} == {f"node.{x}.seed" for x in ("g0-e0", "e0-f0", "g1-e1", "e1-f1", "f1-g2")}
    sb1 = next(s for s in seeds if s["name"] == "node.f1-g2.seed")["result"]["proposed"]["M1:ladder.f1-g2.pi.freq"]
    assert sb1 == pytest.approx(TRUTH.f_sb(1), abs=0.02)       # energy conservation from the rungs just calibrated


def test_manipulate_ends_with_the_model_values(ladder):
    """The same device with Fock levels up to 6 (the gain-to-alpha scan goes to |alpha| 1.15; with 3 levels the cut
    ladder bends the vacuum parity and the free-offset test fails, -0.12 to -0.20)."""
    ctx, _ = ladder
    r = go(ctx, "manipulate", model=replace(TRUTH, n_max=6), seed=4)
    assert r["ok"], (r.get("error"), [(n["node"], n["status"], n["attempts"][-1]["text"]) for n in r["nodes"]
                                      if n["status"] != "ok"])
    from tests.labdev.test_m1_sim import _true_revival
    assert m1(ctx, "revival_time") == pytest.approx(_true_revival(TRUTH), abs=0.04)
    assert m1(ctx, "freq") == pytest.approx(TRUTH.f_m, abs=0.01)
    # the sim's vacuum width is 3-4 % narrower than CavityModel.gain_to_alpha says, for any parity wait and without
    # decay (41.2-41.4 against 39.96 with ideal values, n_max 6 and 8): a property of the model's displacement, open
    assert m1(ctx, "gain_to_alpha") == pytest.approx(TRUTH.gain_to_alpha(0.05), rel=0.05)
    assert m1(ctx, "alpha_scale") == pytest.approx(1.0, abs=0.08)
    c = ctx.v["q"]["readout.confusion.active_reset"]
    assert c[0] > 0.9 and c[3] > 0.9


def test_a_forced_failure_stops_and_keeps_the_passed_values():
    """A change limit that nothing can meet (the N = 1 map of f0-g1 may move the frequency by at most 1 Hz): the phase
    stops at f0-g1.n1_map with CHANGE_TOO_LARGE (no rule: a person looks); the values written before it stay; nothing
    after it runs or writes."""
    ctx = Ctx(config())
    fast = {**FAST, "f0-g1.n1_map": dict(FAST["f0-g1.n1_map"], max_jump=1e-6)}
    r = go(ctx, "ladder", params=fast)
    st = {n["node"]: n["status"] for n in r["nodes"]}
    assert not r["ok"] and r["stopped"] == "f0-g1.n1_map", (r.get("error"), st)
    assert "change_too_large" in r["error"]
    n1 = next(n for n in r["nodes"] if n["node"] == "f0-g1.n1_map")["attempts"]
    assert len(n1) == 1 and n1[0]["proposal"] == {}                 # no rule for a change limit, nothing proposed
    assert st["f0-g1.ea_freq"] == "ok" and st["f0-g1.lenrabi_final"] == "not run" and st["g1-e1.seed"] == "not run"
    assert m1(ctx, "ladder.g0-e0.pi.freq") == pytest.approx(TRUTH.f_ge, abs=0.008)
    assert m1(ctx, "ladder.f0-g1.pi.freq") == pytest.approx(TRUTH.f_sb(0), abs=0.02)      # from ea_freq, kept
    assert m1(ctx, "ladder.f0-g1.pi.length") == pytest.approx(M["ladder.f0-g1.pi.length"], abs=0.02)
    assert not any(k.startswith(("ladder.g1-e1", "ladder.e1-f1", "ladder.f1-g2")) for _, k, _ in ctx.params)
    assert m1(ctx, "ladder.f1-g2.pi.freq") == SPOIL["ladder.f1-g2.pi.freq"]


def test_rerun_after_a_qubit_change_reaches_the_ladder_and_manipulate():
    """A new q:qubit.f_ge (the qubit phase moved it): the rerun set of the ladder phase starts at the g0-e0 seed; the
    manipulate phase runs only the nodes that read the qubit's pi/2 or the ladder below them."""
    by = calib.rerun_by_phase(["q:qubit.f_ge"])
    assert by["ladder"][0] == "g0-e0.seed"
    assert {"revival_time", "parity_freq", "cavity_ramsey", "single_shot_ar", "gain_to_alpha"} == set(by["manipulate"])
    by = calib.rerun_by_phase(["M1:ladder.f1-g2.pi.length"])
    assert by["ladder"] == ["f1-g2.ea_freq", "f1-g2.n1_map", "f1-g2.lenrabi_final"] and by["manipulate"] == []
    ctx = Ctx(config())
    r = go(ctx, "manipulate", rerun="M1:ladder.f1-g2.pi.length")
    assert r["ok"] and r["nodes"] == []


def test_final_length_rabi_is_unbiased_at_the_node_default():
    """Known truth: the ideal device, the f0-g1 final length Rabi at the node's default (100 points over 3 pi) and at
    the old 1.5 pi gives the model's pi length within 1.5 %. Until 12-18 this was a strict xfail (0.4999 / 0.5016 / 0.548 on 1.5 / 3 / 5 pi
    against 0.5268): the simulator played the requested length steps while the data's x were the compiler's
    generator-snapped steps (tests/labdev/test_sim_played_lengths.py); the estimator was right."""
    from mmlab.calib import m1 as C
    from mmlab.core.node import view
    from tests.labdev.test_m1_sim import device
    from tests.labdev.test_m1_sim import go as go_scan
    nd = calib.graphs()["ladder"]["f0-g1.lenrabi_final"]
    assert nd.defaults()["span_pi"] == 3.0
    dev = device()
    for seed, span in ((2, {}), (5, {}), (2, {"span_pi": 1.5})):      # the default 3 pi, and the old 1.5 pi
        m = nd(view(dev, nd), reps=300, **span)
        _, r = go_scan(replace(m.scan, fit=C.fit_lenrabi_node), seed=seed)
        assert r["pi_length"] == pytest.approx(M["ladder.f0-g1.pi.length"], rel=0.015), r["pi_length"]


def test_kerr_node_finds_the_kerr():
    """The Kerr node (manipulate, kerr=true) on a model with K = -50 kHz (the 0.15 mA value): writes M1:kerr within
    6 kHz; on a model with K = 0 it writes a value within 6 kHz of 0 (K resolved but small is fine)."""
    for k_true in (-0.05, 0.0):
        model = replace(TRUTH, kerr=k_true, T1_m=1e5, n_max=6)
        ctx = Ctx(model.ideal_values())
        pr = {"kerr": dict(alpha_lo=0.4, alpha_hi=1.2, span=3.0, n=61, reps=200)}
        r = calib.run(ctx, phase="manipulate", kerr=True, only="kerr", avoid_yoko=True,
                      sim=Responder(model, seed=2), params=pr)
        assert r["ok"], r.get("error")
        assert m1(ctx, "kerr") == pytest.approx(k_true, abs=0.006)
