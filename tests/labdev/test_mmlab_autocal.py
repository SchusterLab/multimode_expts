"""mmlab.autocal: the autocal ladder as a labdev job on a fake ctx and the v2 mock soc (backend sim)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from experiments.autocal import Phase, Step
from mmlab import autocal, jobs
from mmlab.autocal import UnportedExperiment, port_class
from mmlab.station import LabdevStation
from tests.labdev.test_mmlab_jobs import FakeCtx, dev, native_dev  # noqa: F401  (the fixtures)
from tests.labdev.test_mmlab_jobs import labdev_device  # noqa: F401


class Ctx(FakeCtx):
    """FakeCtx with the engine's order made visible: which run each value was set after, and progress."""

    def __init__(self, dev):
        super().__init__(dev)
        self.progressed = []
        self.last_code = None

    def save(self, name, data, result, cfg=None, title=None, figure=None, axes=None):
        super().save(name, data, result, cfg, title, figure, axes)
        self.last_code = f"run{len(self.saved)}"
        return len(self.saved)

    def set_param(self, key, value, target=None):
        super().set_param(key, value, target)
        self.params[-1] = self.params[-1] + (self.last_code,)

    def progress(self, done, total):
        self.progressed.append((done, total))


# ------------------------------------------------------------------------------------------------ toy responses
def toy(*responders):
    """MockQickSocV2 respond: one responder per acquisition, in turn (`(k, f)`: f for k acquisitions; None: zeros);
    zeros once they are used up."""
    calls = iter([f for r in responders for f in ([r[1]] * r[0] if isinstance(r, tuple) else [r])])

    def respond(n, reads):
        f = next(calls, None)
        return [np.zeros((n * r, 2), np.int64) if f is None else f(n, r) for r in reads]
    return respond


def blob(centre, sigma=8.0, length=100, seed=0):
    """Single shots: a Gaussian I/Q blob at `centre` (the last read of a shot; earlier reads at the same place)."""
    rng = np.random.default_rng(seed)
    return lambda n, r: np.round(length * rng.normal(np.tile(centre, (n * r, 1)), sigma)).astype(np.int64)


def line(xpts, f0, width=1.0, depth=30.0, noise=0.3, length=100, seed=1):
    """Averaged sweep over xpts (the inner loop, reps outside): a Lorentzian line at f0 in I."""
    rng = np.random.default_rng(seed)
    xpts = np.asarray(xpts, float)

    def f(n, r):
        x = xpts[np.arange(n) % len(xpts)]
        i = depth / (1 + ((x - f0) / width) ** 2) + rng.normal(0, noise, n)
        return np.round(length * np.repeat(np.stack([i, np.zeros(n)], 1), r, axis=0)).astype(np.int64)
    return f


def noise(seed=2, length=100):
    rng = np.random.default_rng(seed)
    return lambda n, r: np.round(length * rng.normal(0, 5, (n * r, 2))).astype(np.int64)


def station_with(respond):
    return LabdevStation.offline(respond=respond)


# ------------------------------------------------------------------------------------------------ classes
def test_port_class_resolves_to_mmlab():
    c = port_class("AmplitudeRabiExperiment")
    assert c.__module__ == "mmlab.experiments.single_qubit.amplitude_rabi"
    # v1's `experiments.PulseProbeSpectroscopyExperiment` depends on the directory listing order (the qubit_cavity copy
    # here); the port is single_qubit's, through mmlab.autocal.BARE_NAMES
    c = port_class("PulseProbeSpectroscopyExperiment")
    assert c.__module__ == "mmlab.experiments.single_qubit.pulse_probe_spectroscopy"


def test_unported_class_names_it():
    with pytest.raises(UnportedExperiment, match="NoSuchPortExperiment"):
        port_class("single_qubit.nowhere.NoSuchPortExperiment")


# ------------------------------------------------------------------------------------------------ step selection
def test_select_steps_and_overrides():
    st = LabdevStation.offline()
    every = autocal.build_phases(st, storage_mode="4,5")
    want = [s.name for p in every if p.name == "storage" for s in p.steps if s.name.startswith("storage.M1-S4.")]
    phases = autocal.select(every, ladder="storage,floquet", steps="storage.M1-S4.*",
                            overrides={"*": {"reps": 7}, want[1]: {"reps": 9}})
    assert [p.name for p in phases] == ["storage"] and [s.name for s in phases[0].steps] == want and len(want) > 2
    assert phases[0].steps[1].kwargs(st)["reps"] == 9 and phases[0].steps[2].kwargs(st)["reps"] == 7
    with pytest.raises(ValueError, match="no step matches"):
        autocal.select(every, ladder="floquet", steps="storage.M1-S4.*")
    with pytest.raises(ValueError, match="unknown phase"):
        autocal.select(every, ladder="storage,storge")
    # the readout, qubit, ladder and manipulate phases are node graphs (mmlab.calib), not v1 phases any more
    assert not {"readout", "qubit", "ladder", "manipulate"} & {p.name for p in every}


# ------------------------------------------------------------------------------------------------ the job
def test_zero_data_stops_cleanly(dev):  # noqa: F811
    """Mock zeros: the storage spectroscopy cannot fit flat data -> supervise tries its rules, then the phase stops
    there; every try is a labdev run, nothing is written back, the job is done but not ok."""
    ctx = Ctx(dev)
    name = "storage.M1-S4.spec"
    out = jobs.autocal(ctx, ladder="storage", steps=name, overrides='{"*": {"reps": 10}}')
    assert {s["name"] for s in ctx.saved} == {f"autocal.{name}"}
    ss = ctx.saved[0]
    assert ss["result"]["ok"] is False and ss["result"]["reason"]
    assert ctx.params == []
    assert out["ok"] is False and out["error"].startswith(f"stopped at {name}")
    assert out["recoveries"][-1]["action"] == "stop"
    assert all(s["ok"] is False for s in out["steps"]) and out["steps"][0]["run"] == "run1"
    assert out["n_planned"] == 1


def test_zero_data_no_recovery(dev):  # noqa: F811
    ctx = Ctx(dev)
    name = "storage.M1-S4.spec"
    out = jobs.autocal(ctx, ladder="storage", steps=name, overrides='{"*": {"reps": 10}}', recover="false")
    assert [s["name"] for s in ctx.saved] == [f"autocal.{name}"] and out["recoveries"] == []
    assert out["ok"] is False and out["error"].startswith(f"stopped at {name}")


# ------------------------------------------------------------------------------------------------ the graph phases
class LiveCtx(Ctx):
    """ctx.device() shows the values set so far in the job, as labdev's worker does."""

    def __init__(self, dev):
        import copy
        super().__init__(copy.deepcopy(dev))

    def set_param(self, key, value, target=None):
        super().set_param(key, value, target)
        node = self.dev.setdefault(self.dev.get("targets_key", "targets"), {}).setdefault(target, {}) if target else self.dev
        *path, last = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[last] = value


def test_graph_phases_need_a_native_configuration(dev):  # noqa: F811
    """On a v1-form configuration (the flux-* branches until they are migrated) the job refuses at its start: it does
    not skip readout/qubit and go on with the v1 phases; no run, no value."""
    for ladder in ("readout,qubit", "qubit,ladder", "manipulate", "all"):
        ctx = Ctx(dev)
        with pytest.raises(RuntimeError, match="readout/qubit/ladder/manipulate phases need a native configuration: "
                                               "run mmlab.migrate:native first"):
            autocal.autocal(ctx, ladder=ladder)
        assert ctx.saved == [] and ctx.params == []


def test_graph_phases_run_first_and_the_v1_phases_see_their_values(native_dev, monkeypatch):  # noqa: F811
    """ladder=qubit,storage: the qubit graph (mmlab.calib.run) runs first in the job; the v1 storage phase after it is
    built from the configuration the graph wrote."""
    from experiments.autocal._core import Outcome
    from mmlab import calib
    calls, seen = [], []

    def fake_run(ctx, phase, **kw):
        calls.append(phase)
        ctx.set_param("qubit.f_ge", 3570.125, target="q")
        return dict(ok=True, phase=phase, stopped=None, nodes=[], written={"q:qubit.f_ge": 3570.125})

    def look(station, expt, kw):
        seen.append(float(station.hardware_cfg.device.qubit.f_ge[0]))
        return Outcome(ok=True)
    monkeypatch.setattr(calib, "run", fake_run)
    monkeypatch.setattr(autocal, "default_phases", lambda station, **k: [Phase("storage", [Step("storage.look", None,
                                                                         {}, lambda s: {}, look)])])
    out = autocal.autocal(LiveCtx(native_dev), ladder="qubit,storage")
    assert calls == ["qubit"] and seen == [3570.125]
    assert out["ok"] and out["graph"][0]["phase"] == "qubit" and "q:qubit.f_ge" in out["updated"]


def test_a_stopped_graph_phase_stops_the_job(native_dev):  # noqa: F811
    """Mock zeros: the readout node cannot fit the shots; after its recoveries the graph stops, and no v1 phase runs."""
    ctx = LiveCtx(native_dev)
    out = autocal.autocal(ctx, ladder="readout,storage")
    assert out["ok"] is False and out["error"].startswith("graph phase readout")
    assert ctx.saved and {s["name"] for s in ctx.saved} == {"node.readout"} and ctx.params == []
    assert out["graph"][0]["stopped"] == "readout"


def test_all_runs_the_four_graph_phases_in_order_then_the_v1_phases(native_dev, monkeypatch):  # noqa: F811
    """ladder=all: readout, qubit, ladder (with ladder_top) and manipulate run as graphs, in that order, in this job;
    then the v1 phases (storage, floquet, acceptance), never a v1 ladder or manipulate phase."""
    from experiments.autocal._core import Outcome
    from mmlab import calib
    calls, v1 = [], []

    def fake_run(ctx, phase, **kw):
        calls.append((phase, kw.get("top")))
        return dict(ok=True, phase=phase, stopped=None, nodes=[], written={})

    def look(station, expt, kw):
        v1.append("ran")
        return Outcome(ok=True)
    monkeypatch.setattr(calib, "run", fake_run)
    monkeypatch.setattr(autocal, "build_phases", lambda station, **k: [
        Phase(n, [Step(f"{n}.look", None, {}, lambda s: {}, look)]) for n in ("storage", "floquet", "acceptance")])
    out = autocal.autocal(LiveCtx(native_dev), ladder="all", ladder_top=3)
    assert calls == [("readout", 3), ("qubit", 3), ("ladder", 3), ("manipulate", 3)]
    assert out["ok"] and [s["step"] for s in out["steps"]] == ["storage.look", "floquet.look", "acceptance.look"]
    calls.clear()
    out = autocal.autocal(LiveCtx(native_dev), ladder="manipulate")
    assert calls == [("manipulate", 2)] and out["steps"] == [] and out["ok"]


def test_a_stopped_ladder_graph_stops_before_manipulate(native_dev, monkeypatch):  # noqa: F811
    from mmlab import calib
    calls = []

    def fake_run(ctx, phase, **kw):
        calls.append(phase)
        stop = phase == "ladder"
        return dict(ok=not stop, phase=phase, stopped="f0-g1.n1_map" if stop else None, nodes=[], written={},
                    **({"error": "stopped at f0-g1.n1_map: change_too_large"} if stop else {}))
    monkeypatch.setattr(calib, "run", fake_run)
    out = autocal.autocal(LiveCtx(native_dev), ladder="ladder,manipulate,storage")
    assert calls == ["ladder"] and out["ok"] is False and out["error"].startswith("graph phase ladder")


def test_the_driven_frame_is_refused(native_dev):  # noqa: F811
    ctx = LiveCtx(native_dev)
    with pytest.raises(ValueError, match="rest frame only"):
        autocal.autocal(ctx, ladder="ladder", ladder_frame="driven")
    assert ctx.saved == [] and ctx.params == []


def test_dataset_write_back(dev, monkeypatch):  # noqa: F811
    """A step that changes the man1-storage-swap dataset: the CSV text goes back as mm.storage_swap_csv."""
    from experiments.autocal._core import Outcome
    from experiments.autocal._util import ds_item

    def kw(s):
        return {}

    def evaluate(station, expt, kw):
        return Outcome(ok=True, changes=[ds_item(station, "M1-S1", "freq", 1234.5)])
    phases = [Phase("storage", [Step("storage.seed", None, {}, kw, evaluate)])]
    monkeypatch.setattr(autocal, "default_phases", lambda station, **k: phases)
    ctx = Ctx(dev)
    out = autocal.autocal(ctx, ladder="storage", station=LabdevStation.offline())
    assert out["ok"] is True and out["updated"] == ["mm.storage_swap_csv"]
    ((_, key, text, run),) = ctx.params
    assert run == "run1" and "1234.5" in text
    from mmlab import config
    vals = dict(dev["mm"], storage_swap_csv=text)
    cfg = config.from_values({"mm": vals}, dev["mm_hw"])
    assert cfg.device.storage._ds_storage.get_freq("M1-S1") == pytest.approx(1234.5)


def test_unported_step_stops_the_ladder(dev, monkeypatch):  # noqa: F811
    from experiments.autocal._core import Outcome
    phases = [Phase("storage", [
        Step("storage.res", "ResonatorSpectroscopyExperiment", dict(expts=5, reps=5, relax_delay=50, pulse_e=False,
             pulse_f=False, pulse_cavity=False, cavity_pulse=[4984.37, 800, 2, 0], qubit=0, start=749.0, step=0.01),
             lambda s: {}, lambda s, e, kw: Outcome(ok=True)),
        Step("storage.new", "single_qubit.nowhere.NoSuchPortExperiment", {}, lambda s: {}, lambda s, e, kw: Outcome(ok=True)),
        Step("storage.after", None, {}, lambda s: {}, lambda s, e, kw: Outcome(ok=True)),
    ])]
    monkeypatch.setattr(autocal, "default_phases", lambda station, **k: phases)
    ctx = Ctx(dev)
    out = autocal.autocal(ctx, ladder="storage", recover=False)
    assert out["unported"] == ["single_qubit.nowhere.NoSuchPortExperiment"]
    assert [s["name"] for s in ctx.saved] == ["autocal.storage.res", "autocal.storage.new"]
    bad = ctx.saved[1]["result"]
    assert bad["ok"] is False and "UnportedExperiment" in bad["reason"] and "NoSuchPortExperiment" in bad["reason"]
    assert out["ok"] is False and "NoSuchPortExperiment" in out["error"]


# ------------------------------------------------------------------------------------------------ the 12-10 night plan
def test_storage_modes():
    assert autocal.storage_modes(4) == [4]
    assert autocal.storage_modes("4,5,6,7") == [4, 5, 6, 7]
    assert autocal.storage_modes("[4, 6]") == [4, 6]
    assert autocal.storage_modes([5, "7"]) == [5, 7]


def test_night_plan_phases_all_ported():
    """ladder=all ladder_top=3 storage_mode=4,5,6,7 is the v1 plan_b: every phase in order, M1-S4..S7, the
    Floquet steps of each mode and the 12 ordered pairs x (coarse, fine), the walk n=3; every class has a port."""
    st = LabdevStation.offline()
    phases = autocal.select(autocal.build_phases(st, storage_mode="4,5,6,7"), ladder="all")
    names = [p.name for p in phases]
    assert names[0] == "storage"                 # readout, qubit, ladder, manipulate: node graphs (mmlab.calib)
    assert names[-2:] == ["floquet", "acceptance"] and names.count("storage") == 4
    steps = [s.name for p in phases for s in p.steps]
    for m in (4, 5, 6, 7):
        assert f"storage.M1-S{m}.converged" in steps and f"floquet.M1-S{m}.ea_gain_fine" in steps
    assert len([s for s in steps if s.startswith("floquet.phase_")]) == 24
    assert steps[-2:] == ["acceptance.readout_calibration", "acceptance.walk_n3"]
    status = autocal.port_status(phases)
    assert not [p for p in status if "error" in p], [p for p in status if "error" in p]
    stark = [p for p in status if p["expt"].endswith("SidebandStarkAmplificationProgram")]
    assert len(stark) == 24 and stark[0]["port"].startswith("mmlab.experiments.qsim.sideband_stark:")
    # select / overrides keep the program of a Floquet phase-matrix step
    one = autocal.select(autocal.build_phases(st, storage_mode=[4, 5]), ladder="floquet",
                         steps="floquet.phase_coarse.*", overrides={"*": {"reps": 3}})
    assert [s.program for s in one[0].steps] == ["qsim.sideband_stark.SidebandStarkAmplificationProgram"] * 2


def _forced(monkeypatch):
    """Every step's check passes: what runs is the real cfg, compiled and acquired on the mock soc."""
    from experiments.autocal._core import Outcome
    real = autocal.build_phases

    def forced(station, **k):
        out = []
        for p in real(station, **k):
            steps = []
            for s in p.steps:
                n = replace(s, evaluate=lambda st, e, kw: Outcome(ok=True))
                if hasattr(s, "program"):
                    n.program = s.program
                steps.append(n)
            out.append(replace(p, steps=steps))
        return out
    monkeypatch.setattr(autocal, "build_phases", forced)


def test_floquet_and_acceptance_run_on_mock(dev, monkeypatch):  # noqa: F811
    """One mode's Floquet error amplification, one phase-matrix pair (the Stark program port, passed as ExptProgram)
    and the acceptance phase build, compile and acquire on the v2 mock soc (checks forced to pass)."""
    _forced(monkeypatch)
    ctx = Ctx(dev)
    out = autocal.autocal(ctx, ladder="floquet,acceptance", storage_mode="4,5", station=LabdevStation.offline(),
                          steps="floquet.M1-S4.*,floquet.phase_coarse.S4<-S5,acceptance.*",
                          overrides='{"*": {"reps": 2, "rounds": 1}}')
    assert out["ok"] is True, out
    assert out["n_steps"] == 7 and out["unported"] == []
    by = {s["name"]: s for s in ctx.saved}
    assert by["autocal.floquet.phase_coarse.S4<-S5"]["cfg"]["port"].endswith(":SidebandStarkAmplificationExperiment")
    assert by["autocal.acceptance.walk_n3"]["data"]


def test_supervise_skips_a_storage_mode(dev, monkeypatch):  # noqa: F811
    """A storage mode whose check fails with no rule left is skipped (values kept); the next mode runs."""
    from experiments.autocal._core import Outcome
    bad = lambda s, e, kw: Outcome(ok=False, info=dict(reason="change above its limit"))
    good = lambda s, e, kw: Outcome(ok=True)
    phases = [Phase("storage", [Step("storage.M1-S4.spec", None, {}, lambda s: {}, bad),
                                Step("storage.M1-S4.converged", None, {}, lambda s: {}, good),
                                Step("storage.M1-S5.spec", None, {}, lambda s: {}, good)])]
    monkeypatch.setattr(autocal, "build_phases", lambda station, **k: phases)
    ctx = Ctx(dev)
    out = autocal.autocal(ctx, ladder="storage", station=LabdevStation.offline())
    assert out["ok"] is True, out
    assert [s["step"] for s in out["steps"]] == ["storage.M1-S4.spec", "storage.M1-S5.spec"]
    assert out["skipped"][0]["step"] == "storage.M1-S4.spec"
    assert out["recoveries"][0]["action"].startswith("skip to storage.M1-S5.spec")


# ------------------------------------------------------------------------------------------- storage swap length Rabi
def test_storage_rabi_runs_on_request_only():
    st = LabdevStation.offline()
    every = autocal.build_phases(st, storage_mode="1,7")
    assert "storage_rabi" not in [p.name for p in autocal.select(every, ladder="all")]
    ph = autocal.select(every, ladder="storage_rabi")
    assert [s.name for p in ph for s in p.steps] == ["storage_rabi.M1-S1.len_rabi", "storage_rabi.M1-S7.len_rabi"]


@pytest.mark.parametrize("pi", [0.43, 0.83, 1.6])
def test_storage_rabi_eval_recovers_known_pi_length(pi):
    """Known truth: a decaying swap oscillation with its first minimum at `pi` (qubit excited while the photon is in
    M1). The step applies pi and h_pi = pi / 2 within 2 % and leaves the gain."""
    from types import SimpleNamespace
    from slab import AttrDict
    from experiments.autocal import _storage
    st = LabdevStation.offline()
    rng = np.random.default_rng(1)
    x = 0.02 + 0.05 * np.arange(60)
    y = 0.5 + 0.4 * np.cos(np.pi * x / pi) * np.exp(-x / 6) + rng.normal(0, 0.02, x.size)
    expt = SimpleNamespace(data=dict(xpts=x, avgi=y, avgq=np.zeros_like(y), amps=np.abs(y)), cfg=AttrDict({"expt": {}}))
    out = _storage._rabi_eval("M1-S1")(st, expt, {})
    assert out.ok, out.info
    ch = {c.label: c.new for c in out.changes}
    assert ch["ds M1-S1 pi"] == pytest.approx(pi, rel=0.02) and ch["ds M1-S1 h_pi"] == pytest.approx(pi / 2, rel=0.02)
    assert out.info["gain"] == int(st.ds_storage.get_gain("M1-S1"))


def test_storage_rabi_eval_rejects_flat_data():
    from types import SimpleNamespace
    from slab import AttrDict
    from experiments.autocal import _storage
    st = LabdevStation.offline()
    x = 0.02 + 0.05 * np.arange(60); y = 0.5 + np.random.default_rng(2).normal(0, 0.02, x.size)
    expt = SimpleNamespace(data=dict(xpts=x, avgi=y, avgq=np.zeros_like(y), amps=np.abs(y)), cfg=AttrDict({"expt": {}}))
    out = _storage._rabi_eval("M1-S1")(st, expt, {})
    assert not out.ok and not out.changes


def test_dataset_write_back_native(native_dev, monkeypatch):  # noqa: F811
    """The same step on a configuration with native keys: one key of the row target, not the CSV text."""
    from experiments.autocal._core import Outcome
    from experiments.autocal._util import ds_item

    def evaluate(station, expt, kw):
        return Outcome(ok=True, changes=[ds_item(station, "M1-S1", "freq", 1234.5)])
    phases = [Phase("storage", [Step("storage.seed", None, {}, lambda s: {}, evaluate)])]
    monkeypatch.setattr(autocal, "default_phases", lambda station, **k: phases)
    ctx = Ctx(native_dev)
    out = autocal.autocal(ctx, ladder="storage")
    assert out["ok"] is True and out["updated"] == ["M1-S1:swap.freq"]
    assert ctx.params == [("M1-S1", "swap.freq", 1234.5, "run1")]
