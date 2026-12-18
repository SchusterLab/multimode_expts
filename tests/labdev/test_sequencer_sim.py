"""The qubit timelines through the whole path with known truth: timeline -> compile (qick 0.2.450) -> the core's mock
board answered by mmlab.core.sim -> acquisition -> the fitting/ estimator. The model's numbers are the truth; the
estimators must find them (and must refuse a scan with no signal). One test runs the labdev job entry
(mmlab.qubit.run) on a fake ctx with backend sim: one ctx.save with arrays, result, timeline and compile report.

`uv run tools/test_labdev.py tests/labdev/test_sequencer_sim.py`
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from mmlab import qubit as Q
from mmlab.core.device import Device
from mmlab.core.mock import MockQickSocV2, snapshot_soccfg
from mmlab.core.pulse import Sweep
from mmlab.core.run import acquire, analyze
from mmlab.core.sim import Model, Responder

SOCCFG = snapshot_soccfg()
WIRING = {"dacs": {"qubit": {"ch": [2], "nyquist": [1]}, "readout": {"ch": [5], "nyquist": [1]},
                   "manipulate_in": {"ch": [3], "nyquist": [2]}, "flux_low": {"ch": [1], "nyquist": [1]},
                   "flux_high": {"ch": [1], "nyquist": [1]}, "sideband": {"ch": [0], "nyquist": [1]},
                   "storage_in": {"ch": [None], "nyquist": [2]}},
          "adcs": {"readout": {"ch": [0]}}}
SIGMA = 0.035
TRUTH = Model(f_ge=3566.80, f_ef=3422.55, T1=60.0, T1_ef=30.0, T2=40.0, T2_ef=15.0, noise=20.0)
CAL_F_GE, CAL_F_EF = 3566.65, 3422.62          # what the calibration believes: 150 kHz low, 70 kHz high


def q_values(model=TRUTH, gain_error=1.0, ef_gain_error=1.0, **extra) -> dict:
    """The calibration a person would have (native keys -> Device): frequencies slightly off, pi gains off by
    `gain_error` (ge) and `ef_gain_error`, readout aligned."""
    pg, pe = model.pi_gain(SIGMA, transition="ge") * gain_error, model.pi_gain(SIGMA, transition="ef") * ef_gain_error
    f, g = model.f_res, 0.0244
    ph = model.aligned_phase(f)
    q = {"qubit.f_ge": CAL_F_GE, "qubit.f_ef": CAL_F_EF,
         "qubit.pi_gain": pg, "qubit.pi_sigma": SIGMA, "qubit.hpi_gain": pg / 2, "qubit.hpi_sigma": SIGMA,
         "qubit.pi_ef_gain": pe, "qubit.pi_ef_sigma": SIGMA, "qubit.hpi_ef_gain": pe / 2, "qubit.hpi_ef_sigma": SIGMA,
         "readout.freq": f, "readout.gain": g, "readout.length": 2.0, "readout.trig_offset": 0.47, "readout.phase": ph,
         "readout.threshold": model.threshold(f, g, ph), "readout.relax_delay": 1.0,
         "readout.Ig": model.blob(f, g, ph, 0).real, "readout.Ie": model.blob(f, g, ph, 1).real, **extra}
    return q


def qubit(model=TRUTH, gain_error=1.0, ef_gain_error=1.0, **extra):
    return Device.from_values({"q": q_values(model, gain_error, ef_gain_error, **extra)}, WIRING, strict=True).q


def go(scan, model=TRUTH, seed=1):
    soc = MockQickSocV2(SOCCFG, respond=Responder(model, seed=seed))
    data = acquire(scan, soc, SOCCFG, WIRING)
    return data, analyze(scan, data)


def test_ramsey_finds_the_detuning_and_t2():
    q = qubit()
    _, r = go(Q.ramsey(q, Sweep(0.01, 30.01, 151), detuning=0.5, reps=300))
    assert r["ok"], r["reason"]
    assert r["delta"] == pytest.approx(TRUTH.f_ge - CAL_F_GE, abs=0.005)       # +0.150 MHz
    assert r["decay"] == pytest.approx(TRUTH.T2, rel=0.25)


def test_ef_ramsey_finds_the_ef_detuning():
    q = qubit()
    _, r = go(Q.ramsey(q, Sweep(0.01, 10.01, 101), detuning=1.0, transition="ef", reps=300))
    assert r["ok"], r["reason"]
    assert r["delta"] == pytest.approx(TRUTH.f_ef - CAL_F_EF, abs=0.01)        # -0.070 MHz


def test_ramsey_without_signal_is_refused():
    dead = replace(TRUTH, rabi_ge=1e-6, rabi_ef=1e-6)
    _, r = go(Q.ramsey(qubit(), Sweep(0.01, 30.01, 151), detuning=0.5, reps=100), model=dead)
    assert not r["ok"] and r["reason"]


def test_t1():
    _, r = go(Q.t1(qubit(), Sweep(0, 300, 61), reps=300))
    assert r["ok"], r["reason"]
    assert r["T1"] == pytest.approx(TRUTH.T1, rel=0.15)


def test_ef_t1():
    """pi_ge pi_ef, wait, pi_ge: f stays f, e (from f) goes to g. With T1 >> T1_ef the signal is P_f(t): T1_ef."""
    m = replace(TRUTH, T1=2000.0, T1_ef=30.0)
    d, r = go(Q.t1(qubit(m), Sweep(0, 150, 61), transition="ef", reps=300), model=m)
    assert r["ok"], r["reason"]
    assert r["T1"] == pytest.approx(m.T1_ef, rel=0.15)


@pytest.mark.parametrize("transition", ["ge", "ef"])
def test_amplitude_rabi_finds_the_pi_gain(transition):
    q = qubit(**{"gain_error" if transition == "ge" else "ef_gain_error": 1.3})
    true_pi = TRUTH.pi_gain(SIGMA, transition=transition)
    _, r = go(Q.amplitude_rabi(q, Sweep(0, 2.2 * true_pi, 81), transition, reps=300))
    assert r["ok"], r["reason"]
    assert r["pi_gain"] == pytest.approx(true_pi, rel=0.03)


def test_qubit_spectroscopy_ge_finds_the_line():
    q = qubit()
    _, r = go(Q.qubit_spectroscopy(q, Sweep(CAL_F_GE - 3, CAL_F_GE + 3, 121), gain=0.002, length=5.0, reps=200))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(TRUTH.f_ge, abs=0.03)


def test_qubit_spectroscopy_ef_finds_the_line():
    q = qubit()
    _, r = go(Q.qubit_spectroscopy(q, Sweep(CAL_F_EF - 3, CAL_F_EF + 3, 121), gain=0.003, length=5.0,
                                   transition="ef", reps=200))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(TRUTH.f_ef, abs=0.03)


def test_resonator_spectroscopy_finds_the_resonator():
    q = qubit()
    f = TRUTH.f_res
    _, r = go(Q.resonator_spectroscopy(q, Sweep(f - 1.5, f + 1.5, 151), reps=100, relax=1.0))
    assert r["ok"], r["reason"]
    assert r["freq"] == pytest.approx(TRUTH.f_res, abs=0.03)


def test_single_shot():
    q = qubit()
    d, r = go(Q.single_shot(q, reps=2000))
    assert r["ok"], r["reason"]
    assert d.shots["m"].shape == (2000, 2)
    sep = abs(TRUTH.blob(q.readout.freq, q.readout.gain, q.readout.phase, 1)
              - TRUTH.blob(q.readout.freq, q.readout.gain, q.readout.phase, 0)) / TRUTH.noise
    assert r["separation_widths"] == pytest.approx(sep, rel=0.15)
    # the readout is aligned: g -> e along +I
    assert abs(r["angle_deg"]) < 5


def test_single_shot_with_active_reset_heralds():
    q = qubit()
    d, r = go(Q.single_shot(q, reps=1000, active_reset_first=True))
    assert d.reads == ["reset_ge", "reset_ef", "herald", "m"]
    assert r["ok"], r["reason"]
    assert r["herald_kept"] > 0.9


def test_active_reset_resets_an_excited_qubit():
    """A pi pulse before the reset: after the reset the herald reads g (the branch flipped it back)."""
    from mmlab.core.run import Scan
    from mmlab.core.timeline import Timeline, measure, play
    long_t1 = replace(TRUTH, T1=600.0, T1_ef=300.0, noise=8.0)   # T1 = 60 us: 4 % decay during each 2.7 us read
    q = qubit(long_t1)
    tl = Timeline(play(q.ge.pi()), Q.active_reset(q, ef=True, herald=False), measure(q.readout, "after"))
    d, _ = go(Scan("reset_check", tl, [], None, reps=2000, shots=True), model=long_t1)
    first = d.shots["reset_ge"].real > q.readout.threshold
    after = d.shots["after"].real > q.readout.threshold
    assert first.mean() > 0.9                     # the qubit was excited
    assert after.mean() < 0.05                    # and is reset


def test_echo_t2():
    _, r = go(Q.echo(qubit(), Sweep(0, 120, 61), reps=300))
    assert r["ok"], r["reason"]
    assert r["T1"] == pytest.approx(TRUTH.T2, rel=0.25)          # fit_t1 on the echo decay: T2 echo (Markovian: T2)


def test_length_rabi_const_finds_the_pi_length():
    q = qubit()
    g = 0.05
    _, r = go(Q.length_rabi(q, Sweep(0.02, 1.22, 61), gain=g, pulse_type="const", reps=300))
    assert r["ok"], r["reason"]
    assert r["pi_length"] == pytest.approx(0.5 / (TRUTH.rabi_ge * g), rel=0.05)


def test_error_amplification_finds_the_pi_gain():
    true_pi = TRUTH.pi_gain(SIGMA)
    q = qubit(gain_error=1.0)
    _, r = go(Q.error_amplification(q, Sweep(0.95 * true_pi, 1.05 * true_pi, 21), n_max=5, reps=200))
    assert r["ok"], r["reason"]
    assert r["best"] == pytest.approx(true_pi, rel=0.01)


class FakeCtx:
    """The parts of labdev's job context that mmlab.core.run uses."""
    setup = "bf5sim"

    def __init__(self, dev):
        self.dev, self.saved, self.lives, self.params = dev, [], [], []
        self.instruments = type("B", (), {"inst": {}, "role": lambda self, r: []})()

    def device(self):
        return self.dev

    def set_param(self, key, value, target=None):
        self.params.append((target, key, value))

    def save(self, name, data, result, cfg=None, title=None, figure=None, axes=None):
        self.saved.append(dict(name=name, data=data, result=result, cfg=cfg, title=title, figure=figure, axes=axes))
        return 7

    def live(self, name, kind="1d", **meta):
        ctx = self

        class S:
            def replace(self, x, **kw):
                ctx.lives.append(("replace", kw.get("note")))

            def row(self, k, v, x=None):
                ctx.lives.append(("row", k))
        return S()


def test_job_entry_on_a_sim_setup():
    """mmlab.qubit.run as labdev would call it: native values in ctx.device() (bf5 flux-0.40mA, 12-17, through
    legacy.values_from_mm as the migration writes them), the core mock board, one run saved with the arrays, the
    estimator's result, the timeline and the compile report."""
    import json
    from pathlib import Path

    from mmlab import legacy
    fx = json.loads((Path(__file__).resolve().parents[1] / "data" / "labdev_config" / "bf5-flux-0.40mA.json").read_text())
    mm: dict = {}
    for k, v in fx["values"][""].items():
        if k.startswith("mm."):
            node = mm
            *path, last = k[3:].split(".")
            for x in path:
                node = node.setdefault(x, {})
            node[last] = v
    values = legacy.values_from_mm(mm)

    def nest(kv):
        out: dict = {}
        for k, v in kv.items():
            node = out
            *path, last = k.split(".")
            for x in path:
                node = node.setdefault(x, {})
            node[last] = v
        return out
    dev = dict(backend={"type": "sim"}, mm_hw=fx["mm_hw"], targets_key="targets",
               targets={t: nest(kv) for t, kv in values.items() if t}, **nest(values.get("", {})))
    ctx = FakeCtx(json.loads(json.dumps(dev, default=str)))
    res = Q.run(ctx, "t1", wait="0:300:31", reps="20", sim=Responder(TRUTH))
    assert res["run"] == 7 and len(ctx.saved) == 1
    s = ctx.saved[0]
    assert s["name"] == "t1_ge" and s["figure"][:4] == b"\x89PNG"
    assert {"wait", "m_I", "m_Q"} <= set(s["data"]) and s["data"]["m_I"].shape == (31,)
    assert s["cfg"]["timeline"]["ops"][0]["op"] == "play" and s["cfg"]["compile"]["reads"] == ["m"]
    json.dumps(s["cfg"])                              # JSON-safe, as labdev stores it
    assert ctx.lives, "live data was sent"


def test_calibrate_readout_finds_the_rotation_and_writes_it():
    """The stored readout phase is 100 deg off (as on bf5 12-17): the job finds the rotation and writes the aligned
    phase, the threshold between the blobs and the blob centres, to target q."""
    import json
    v = q_values()
    true_phase = v["readout.phase"]
    v["readout.phase"] = (true_phase + 100.0) % 360
    nested: dict = {}
    for k, val in v.items():
        node = nested
        *path, last = k.split(".")
        for x in path:
            node = node.setdefault(x, {})
        node[last] = val
    ctx = FakeCtx(json.loads(json.dumps(dict(backend={"type": "sim"}, mm_hw=WIRING, targets_key="targets",
                                            targets={"q": nested}))))
    res = Q.calibrate_readout(ctx, reps=2000, avoid_yoko=True, sim=Responder(TRUTH))
    assert res["ok"] and res["applied"]
    got = {k: val for t, k, val in ctx.params if t == "q"}
    d = (got["readout.phase"] - true_phase + 180) % 360 - 180
    assert abs(d) < 3.0
    f, g = v["readout.freq"], v["readout.gain"]
    assert got["readout.threshold"] == pytest.approx(TRUTH.threshold(f, g, true_phase), abs=0.1 * TRUTH.noise)
    assert got["readout.Ie"] - got["readout.Ig"] == pytest.approx(
        abs(TRUTH.blob(f, g, true_phase, 1) - TRUTH.blob(f, g, true_phase, 0)), rel=0.05)
    # not applied: proposes only
    ctx2 = FakeCtx(ctx.dev)
    res2 = Q.calibrate_readout(ctx2, reps=500, avoid_yoko=True, sim=Responder(TRUTH), apply="false")
    assert not res2["applied"] and not ctx2.params and "proposed" in res2


# ---- relax: the wait after the readout, per experiment (q:readout.relax_delay by default) -------------------------
RELAX_CASES = {
    "qubit_spectroscopy": dict(freq=Sweep(3566, 3567, 11)),
    "qubit_spectroscopy_ef": dict(freq=Sweep(3422, 3423, 11), transition="ef"),
    "amplitude_rabi": dict(gain=Sweep(0, 0.5, 11)),
    "length_rabi": dict(length=Sweep(0.01, 0.1, 4)),
    "length_rabi_const": dict(length=Sweep(0.02, 0.2, 4), pulse_type="const", gain=0.05),
    "ramsey": dict(wait=Sweep(0.01, 1.01, 11)),
    "t1": dict(wait=Sweep(0, 10, 11)),
    "echo": dict(wait=Sweep(0, 10, 11)),
    "single_shot": dict(),
    "error_amplification": dict(x=Sweep(0.1, 0.2, 11), n_max=2),
}


def _last_wait(scan):
    tl = scan.timeline if scan.outer is None else scan.outer.build(scan.outer.values[0])
    last = tl.ops[-1]
    assert type(last).__name__ == "Delay", f"{scan.name}: the shot does not end with the relax wait"
    return last.t


@pytest.mark.parametrize("case", sorted(RELAX_CASES))
def test_relax_overrides_the_configured_wait(case):
    name = case.removesuffix("_ef").removesuffix("_const")
    kw = RELAX_CASES[case]
    q = qubit(**{"readout.relax_delay": 2500.0})
    default = Q.EXPERIMENTS[name](q, **kw)
    short = Q.EXPERIMENTS[name](q, **kw, relax=250.0)
    assert _last_wait(default) == 2500.0 and default.meta["relax"] == 2500.0
    assert _last_wait(short) == 250.0 and short.meta["relax"] == 250.0


def test_relax_from_the_command_line():
    """The job entry gets strings: relax=250 is a float wait of 250 us."""
    dev = Device.from_values({"q": q_values(**{"readout.relax_delay": 2500.0})}, WIRING, strict=True)
    scan = Q.build(dev, "t1", wait="0:10:11", relax="250")
    assert _last_wait(scan) == 250.0


def test_relax_reaches_the_compiled_program():
    """The tProc program waits relax after the readout (2500 us by default, 250 us when asked); the pulses do not
    move."""
    from mmlab.core.compile import compile as tl_compile
    from mmlab.core.compile import roles_of, schedule

    def waits(prog):
        return sorted(float(m.t) for m in prog.macro_list if "Delay" in type(m).__name__ and
                      isinstance(m.t, (int, float)) and m.t > 100)
    q = qubit(**{"readout.relax_delay": 2500.0})
    a = tl_compile(Q.t1(q, Sweep(0, 10, 11)).timeline, SOCCFG, WIRING, reps=1)[0]
    b = tl_compile(Q.t1(q, Sweep(0, 10, 11), relax=250.0).timeline, SOCCFG, WIRING, reps=1)[0]
    assert waits(a) == [pytest.approx(2500.0, abs=0.01)] and waits(b) == [pytest.approx(250.0, abs=0.01)]
    sa, sb = schedule(a, {"wait": 3}, roles_of(WIRING)), schedule(b, {"wait": 3}, roles_of(WIRING))
    assert [(r["kind"], r.get("line"), r["t"]) for r in sa] == [(r["kind"], r.get("line"), r["t"]) for r in sb]


# ---- signal(): the principal-axis projection, public for mmlab/calib ----------------------------------------------
@pytest.mark.parametrize("theta", [0.0, 37.0, 90.0, 200.0])
def test_signal_does_not_depend_on_the_readout_phase(theta):
    import numpy as np

    from mmlab.core.run import Data
    x = np.linspace(0, 1, 41)
    truth = 3.0 * np.cos(2 * np.pi * x)                       # what a fit must see, up to sign and offset
    z = (truth + 1.5 + 0.2j) * np.exp(1j * np.deg2rad(theta))
    y = Q.signal(Data(x={"x": x}, units={}, z={"m": z}, shots={}, reads=["m"], report={}))
    c = np.corrcoef(y, truth)[0, 1]
    assert abs(c) == pytest.approx(1.0, abs=1e-9)
    assert np.ptp(y) == pytest.approx(np.ptp(truth), rel=1e-9)  # the full swing, not a projection of it
