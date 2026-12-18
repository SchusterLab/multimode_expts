"""The Floquet phase as a node graph on the simulated board, with known truth: mmlab.core.sim's StorageModel (two
storages, gain-shifted swap resonances, Stark phases between the rows), a configuration whose Floquet rows are far
from the model (as at a new bias: finding 14), and mmlab.calib.run. The seed and the locate chevron must find the
model's Floquet pulse (a pi / pi_frac swap at its gain-shifted resonance), the error amplification must refine it, and
the phase matrix must end with the model's entries. A start whose photon never reaches M1 must stop at the locate
node with READOUT.

`uv run tools/test_labdev.py -n 4 tests/labdev/test_calib_floquet_sim.py`
"""
from __future__ import annotations

import pytest

from mmlab import calib
from mmlab.core.sim import Responder, StorageModel, gauss_area

from .test_calib_storage_sim import Ctx

INF = float("inf")
TWO = StorageModel(n_max=1, T1=INF, T1_ef=INF, T2=INF, T2_ef=INF, T1_m=INF, noise=20.0)
PI_FRAC = 4
SIG = 0.002
FRAMP = gauss_area(SIG, 6 * SIG)


def config(model=TWO, stors=(4, 5)):
    v = model.ideal_storage_values(pi_frac=PI_FRAC, floquet_sigma=SIG)
    for k in stors:
        r = v[f"M1-S{k}"]
        g_line = 1000 / 32766
        r.update({"swap.line_freq": model.swap_freq(k, g_line), "swap.line_gain": g_line,
                  "floquet.freq": r["floquet.freq"] - 0.3, "floquet.gain": 0.6 * r["floquet.gain"]})
        for o in stors:
            if o != k:
                r[f"floquet.phase_from.M1-S{o}"] = 0.0
    return v


def fast(stors=(4, 5)):
    out = {}
    for k in stors:
        r = f"M1-S{k}"
        out[f"{r}.fl_locate"] = dict(n_rows=15, n_lengths=24, reps=100, relax=1.0, reset=False)
        for e in ("fl_ea_freq_coarse", "fl_ea_gain_coarse", "fl_ea_freq_fine", "fl_ea_gain_fine"):
            out[f"{r}.{e}"] = dict(n=31, n_max=4, reps=100, relax=1.0, reset=False)
    for w in ("coarse", "fine"):
        for a in stors:
            for b in stors:
                if a != b:
                    out[f"phase_{w}.S{a}<-S{b}"] = dict(n=31, n_pulses=(0, 2, 4, 6), reps=100, relax=1.0, reset=False)
    return out


def go(ctx, model=TWO, stors=(4, 5), seed=7, params=None, **kw):
    return calib.run(ctx, phase="floquet", stors=",".join(map(str, stors)), avoid_yoko=True,
                     sim=Responder(model, seed=seed), params=params or fast(stors), **kw)


def swap_fraction(model, k, gain, length):
    """The swap angle of one Floquet pulse (in full swaps) in the model."""
    return 2 * model.bs_rate[model.row(k)] * gain * (length + FRAMP)


@pytest.fixture(scope="module")
def run():
    ctx = Ctx(config())
    return ctx, go(ctx)


def test_floquet_graph_locates_and_calibrates_from_a_far_start(run):
    ctx, r = run
    assert r["ok"], (r.get("error"), [(n["node"], n["status"], n["attempts"][-1]["text"]) for n in r["nodes"]
                                      if n["status"] != "ok"])
    for k in (4, 5):
        s = ctx.v[f"M1-S{k}"]
        assert swap_fraction(TWO, k, s["floquet.gain"], s["floquet.length"]) == pytest.approx(1 / PI_FRAC, rel=0.01)
        assert s["floquet.freq"] == pytest.approx(TWO.swap_freq(k, s["floquet.gain"]), abs=0.005)
    # the locate node alone already lands within the EA windows (gain within 10 %, frequency within 50 kHz)
    loc = next(n for n in r["nodes"] if n["node"] == "M1-S4.fl_locate")["written"]
    ideal = TWO.ideal_storage_values(pi_frac=PI_FRAC, floquet_sigma=SIG)["M1-S4"]
    assert loc["M1-S4:floquet.gain"] == pytest.approx(ideal["floquet.gain"], rel=0.03)
    assert loc["M1-S4:floquet.freq"] == pytest.approx(TWO.swap_freq(4, loc["M1-S4:floquet.gain"]), abs=0.05)


def test_phase_matrix_ends_with_the_model_entries(run):
    ctx, r = run
    s4, s5 = ctx.v["M1-S4"], ctx.v["M1-S5"]
    for a, b, sa, sb in ((4, 5, s4, s5), (5, 4, s5, s4)):
        area = TWO.swap_area(b, sb["floquet.gain"], 1.0 / PI_FRAC)
        dur = area - FRAMP + 6 * SIG
        true = TWO.phase_from(a, b, sb["floquet.gain"], area, dur, sa["floquet.gain"])
        assert sa[f"floquet.phase_from.M1-S{b}"] == pytest.approx(true, abs=0.5)


def test_locate_stops_when_no_photon_reaches_m1():
    """The f0-g1 pulse is far off (the photon never enters M1): no row oscillates. The phase stops at the locate node
    (NO_FIT after one more_reps; until 12-18 the dark-level test gave READOUT at once), and nothing is written."""
    v = config()
    v["M1"]["ladder.f0-g1.pi.freq"] += 20.0
    ctx = Ctx(v)
    r = go(ctx, stors=(4,))
    assert not r["ok"] and r["stopped"] == "M1-S4.fl_locate", r.get("error")
    last = next(n for n in r["nodes"] if n["node"] == "M1-S4.fl_locate")["attempts"]
    assert len(last) <= 2 and last[-1]["reason"] in ("readout", "no_fit"), [x["reason"] for x in last]
    assert ctx.v["M1-S4"]["floquet.gain"] != v["M1-S4"]["floquet.gain"]          # the seed wrote
    assert not any(k.startswith("floquet.") and t == "M1-S4" for t, k, _ in ctx.params[2:])
