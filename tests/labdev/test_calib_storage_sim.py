"""The storage phase as a node graph on the simulated board, with known truth: mmlab.core.sim's StorageModel (qutrit x
M1 x storages; beam splitters with a gain-shifted resonance), a configuration from its ideal values with the swap
spoiled, and mmlab.calib.run as labdev would call it. The graph must end with a swap that the model calls a full swap
at its gain-shifted resonance; a mode with no swap must be skipped with its values put back, and the next mode must
still be calibrated.

`uv run tools/test_labdev.py -n 4 tests/labdev/test_calib_storage_sim.py`
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from mmlab import calib
from mmlab.core.sim import Responder, StorageModel, gauss_area

from .test_calib_m1_sim import Ctx as _Ctx
from .test_calib_m1_sim import _nest

INF = float("inf")
ONE = StorageModel(stors=(4,), f_swap=(868.65,), bs_rate=(2.2,), shift=(2.0,), stark=((0.0,),), n_max=1,
                   T1=300.0, T1_ef=150.0, T2=INF, T2_ef=INF, T1_m=INF, noise=20.0)
TWO = StorageModel(n_max=1, T1=INF, T1_ef=INF, T2=INF, T2_ef=INF, T1_m=INF, noise=20.0)
RAMP = gauss_area(0.005, 6 * 0.005)        # the swap's ramps ("":storage.ramp_sigma 5 ns), as envelope area

class Ctx(_Ctx):
    """The setup target "" sits at the top level of ctx.device() (labdev's layout; storage.ramp_sigma is there)."""

    def device(self):
        d = super().device()
        d.update(_nest(self.v.get("", {})))
        d["targets"].pop("", None)
        return d


SPOIL = {"swap.freq": +0.25, "swap.gain": 0.93, "swap.pi": 1.3}


def config(model, stors, **extra):
    v = model.ideal_storage_values(pi_frac=4)
    for k in stors:
        r = v[f"M1-S{k}"]
        r["swap.freq"] += SPOIL["swap.freq"]
        r["swap.gain"] *= SPOIL["swap.gain"]
        r["swap.pi"] *= SPOIL["swap.pi"]
        r["swap.hpi"] = r["swap.pi"] / 2
    for t, kv in extra.items():
        v.setdefault(t, {}).update(kv)
    return v


def fast(stors):
    out = {}
    for k in stors:
        r = f"M1-S{k}"
        out.update({f"{r}.spec": dict(span=2.0, npts=81, reps=150, relax=1.0),
                    f"{r}.chevron": dict(n_lengths=40, reps=100, relax=1.0),
                    f"{r}.lenrabi": dict(reps=150, relax=1.0),
                    **{f"{r}.{e[0]}": dict(n=41, reps=60, relax=1.0) for e in C_EA}})
    return out


from mmlab.calib.storage import EA_STEPS as C_EA  # noqa: E402


def go(ctx, model, stors, seed=5, params=None, **kw):
    return calib.run(ctx, phase="storage", stors=",".join(map(str, stors)), avoid_yoko=True,
                     sim=Responder(model, seed=seed), params=params or fast(stors), **kw)


def full_swap(model, k, gain, pi) -> float:
    """The swap angle (in full swaps) of the calibrated pulse in the model: 2 rate gain (plateau + ramp area)."""
    return 2 * model.bs_rate[model.row(k)] * gain * (pi + RAMP)


@pytest.fixture(scope="module")
def one():
    ctx = Ctx(config(ONE, (4,)))
    return ctx, go(ctx, ONE, (4,))


def test_storage_graph_ends_with_a_full_swap_on_resonance(one):
    ctx, r = one
    assert r["ok"], (r.get("error"), [(n["node"], n["status"], n["attempts"][-1]["text"]) for n in r["nodes"]
                                      if n["status"] != "ok"])
    s = ctx.v["M1-S4"]
    assert full_swap(ONE, 4, s["swap.gain"], s["swap.pi"]) == pytest.approx(1.0, abs=0.01)
    assert s["swap.freq"] == pytest.approx(ONE.swap_freq(4, s["swap.gain"]), abs=0.004)
    assert s["swap.hpi"] == pytest.approx(s["swap.pi"] / 2)
    # the weak line of the spectroscopy: the model's resonance at the spectroscopy gain
    assert s["swap.line_freq"] == pytest.approx(ONE.swap_freq(4, s["swap.line_gain"]), abs=0.02)
    # the length Rabi at the (spoiled) stored gain measured the model's full-swap plateau at that gain
    g0 = SPOIL["swap.gain"] * ONE.ideal_storage_values()["M1-S4"]["swap.gain"]
    lr = next(n for n in r["nodes"] if n["node"] == "M1-S4.lenrabi")["written"]["M1-S4:swap.pi"]
    assert lr == pytest.approx(ONE.swap_area(4, g0) - RAMP, rel=0.015)
    names = [n["node"] for n in r["nodes"]]
    assert names[:5] == ["M1-S4.seed", "M1-S4.spec", "M1-S4.gain_seed", "M1-S4.chevron", "M1-S4.lenrabi"]


def test_a_mode_without_swap_is_skipped_and_put_back():
    """S4 has no swap in the model (rate 1e-6): its first scan node with no rule left skips the group and puts back
    what the group wrote; S5 is still calibrated."""
    dead = replace(TWO, bs_rate=(1e-6, TWO.bs_rate[1]))
    v0 = config(TWO, (4, 5))
    ctx = Ctx(v0)
    r = go(ctx, dead, (4, 5))
    st = {n["node"]: n["status"] for n in r["nodes"]}
    assert r["skipped_groups"] == ["M1-S4"], st
    assert r["ok"] and st["M1-S5.ea_freq_fine2"] == "ok", (r.get("error"), st)
    for k in ("swap.freq", "swap.gain", "swap.pi", "swap.hpi"):
        assert ctx.v["M1-S4"][k] == v0["M1-S4"][k]
    s5 = ctx.v["M1-S5"]
    assert full_swap(TWO, 5, s5["swap.gain"], s5["swap.pi"]) == pytest.approx(1.0, abs=0.01)
    assert s5["swap.freq"] == pytest.approx(TWO.swap_freq(5, s5["swap.gain"]), abs=0.004)


def test_a_working_gain_moves_the_swap_by_the_shift_model():
    """Finding 15 in the sim: the gain seed at a new working gain (1.5 x) puts the chevron window on the model's
    gain-shifted resonance (shift 2 MHz per gain^2), so the chevron passes at once and the graph ends at the new gain."""
    ctx = Ctx(config(ONE, (4,)))
    g1 = 1.5 * ONE.ideal_storage_values()["M1-S4"]["swap.gain"]
    pr = fast((4,))
    pr["M1-S4.gain_seed"] = dict(gain=g1)
    r = go(ctx, ONE, (4,), params=pr)
    assert r["ok"], r.get("error")
    chev = next(n for n in r["nodes"] if n["node"] == "M1-S4.chevron")
    assert len(chev["attempts"]) == 1                     # the window was right the first time
    s = ctx.v["M1-S4"]
    assert s["swap.gain"] == pytest.approx(g1, rel=0.1)
    assert s["swap.freq"] == pytest.approx(ONE.swap_freq(4, s["swap.gain"]), abs=0.004)


def test_ea_gain_finds_a_swap_gain_outside_its_window():
    """The stored gain 15 % low: the window (+- 15 % of it) ends at 0.98 of the full-swap gain. The EA gain node gets
    an edge, moves its window (recentre) and writes the model's full-swap gain at the stored pi. Here the estimator's
    own rule (check_swap_ea: the window end of a gain scan) moves the window; the node's fallback for an edge the
    estimator does not move (bf5 M1-S7 cmvw5) is pinned in tests/test_calib_storage.py. (At 20 % low the scan passes
    on a false product peak at 0.78 of the full-swap gain: finding 1, the EA gain scan is ambiguous without a
    chevron and length Rabi first.)"""
    v = ONE.ideal_storage_values(pi_frac=4)
    g0 = v["M1-S4"]["swap.gain"]
    v["M1-S4"]["swap.gain"] = 0.85 * g0
    ctx = Ctx(v)
    r = go(ctx, ONE, (4,), only="M1-S4.ea_gain")
    assert r["ok"], r.get("error")
    nd = next(n for n in r["nodes"] if n["node"] == "M1-S4.ea_gain")
    rules = [a["rule"] for a in nd["attempts"]]
    assert nd["status"] == "ok" and any(str(x).startswith("recentre") for x in rules), rules
    s = ctx.v["M1-S4"]
    assert full_swap(ONE, 4, s["swap.gain"], s["swap.pi"]) == pytest.approx(1.0, abs=0.03)
