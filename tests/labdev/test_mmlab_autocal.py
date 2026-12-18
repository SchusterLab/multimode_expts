"""mmlab.autocal: the calibration phases of mmlab.calib in ladder order as one labdev job (fake ctx, v2 mock soc); and
mmlab.jobs.port_class, the v1 class name -> port resolver."""
from __future__ import annotations

import pytest

from mmlab import autocal
from mmlab.jobs import UnportedExperiment, port_class
from tests.labdev.test_mmlab_jobs import FakeCtx, dev, native_dev  # noqa: F401  (the fixtures)
from tests.labdev.test_mmlab_jobs import labdev_device  # noqa: F401


class Ctx(FakeCtx):
    """FakeCtx with the engine's order made visible: which run each value was set after."""

    def __init__(self, dev):
        super().__init__(dev)
        self.last_code = None

    def save(self, name, data, result, cfg=None, title=None, figure=None, axes=None):
        super().save(name, data, result, cfg, title, figure, axes)
        self.last_code = f"run{len(self.saved)}"
        return len(self.saved)

    def set_param(self, key, value, target=None):
        super().set_param(key, value, target)
        self.params[-1] = self.params[-1] + (self.last_code,)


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


# ------------------------------------------------------------------------------------------------ classes
def test_port_class_resolves_to_mmlab():
    c = port_class("AmplitudeRabiExperiment")
    assert c.__module__ == "mmlab.experiments.single_qubit.amplitude_rabi"
    # v1's `experiments.PulseProbeSpectroscopyExperiment` depends on the directory listing order (the qubit_cavity copy
    # here); the port is single_qubit's, through mmlab.jobs.BARE_NAMES
    c = port_class("PulseProbeSpectroscopyExperiment")
    assert c.__module__ == "mmlab.experiments.single_qubit.pulse_probe_spectroscopy"


def test_unported_class_names_it():
    with pytest.raises(UnportedExperiment, match="NoSuchPortExperiment"):
        port_class("single_qubit.nowhere.NoSuchPortExperiment")


# ------------------------------------------------------------------------------------------------ the job
def fake(calls, stop=None, write=None):
    """A stand-in for mmlab.calib.run: records (phase, kw), stops at phase `stop`, writes `write` {phase: (key, v)}."""
    def run(ctx, phase, **kw):
        calls.append((phase, kw))
        written = {}
        if write and phase in write:
            key, v = write[phase]
            target, k = key.split(":")
            ctx.set_param(k, v, target=target)
            written[key] = v
        if phase == stop:
            return dict(ok=False, phase=phase, stopped="x.node", nodes=[], written=written,
                        error="stopped at x.node: edge")
        return dict(ok=True, phase=phase, stopped=None, nodes=[], written=written)
    return run


def test_autocal_needs_a_native_configuration(dev):  # noqa: F811
    """On a v1-form configuration the job refuses at its start: no run, no value."""
    for ladder in ("readout,qubit", "storage", "all"):
        ctx = Ctx(dev)
        with pytest.raises(RuntimeError, match="native configuration"):
            autocal.autocal(ctx, ladder=ladder)
        assert ctx.saved == [] and ctx.params == []


def test_unknown_phase_is_refused(native_dev):  # noqa: F811
    ctx = Ctx(native_dev)
    with pytest.raises(ValueError, match="unknown phase"):
        autocal.autocal(ctx, ladder="qubit,walk")
    assert ctx.saved == [] and ctx.params == []


def test_all_runs_every_phase_in_ladder_order_with_its_settings(native_dev, monkeypatch):  # noqa: F811
    """ladder=all: the seven phases, in ladder order whatever order is asked, each through mmlab.calib.run with the
    job's settings; the first phase may use the yoko, later ones not; the report merges the written keys."""
    from mmlab import calib
    calls = []
    monkeypatch.setattr(calib, "run", fake(calls, write={"qubit": ("q:qubit.f_ge", 3570.125)}))
    out = autocal.autocal(LiveCtx(native_dev), ladder="all", ladder_top=3, storage_mode="4,5", walk_n=2, kerr="true")
    assert [c[0] for c in calls] == list(autocal.PHASES)
    assert all(kw["top"] == 3 and kw["stors"] == "4,5" and kw["walk_n"] == 2 and kw["kerr"] == "true"
               for _, kw in calls)
    assert [kw["avoid_yoko"] for _, kw in calls] == [False] + [True] * 6
    assert out["ok"] and out["updated"] == ["q:qubit.f_ge"] and len(out["phases"]) == 7
    calls.clear()
    autocal.autocal(LiveCtx(native_dev), ladder="storage,qubit")
    assert [c[0] for c in calls] == ["qubit", "storage"]


def test_a_stopped_phase_stops_the_job(native_dev, monkeypatch):  # noqa: F811
    from mmlab import calib
    calls = []
    monkeypatch.setattr(calib, "run", fake(calls, stop="ladder"))
    out = autocal.autocal(LiveCtx(native_dev), ladder="ladder,manipulate,storage")
    assert [c[0] for c in calls] == ["ladder"] and out["ok"] is False
    assert out["error"] == "phase ladder: stopped at x.node: edge"


def test_only_start_at_and_stop_at_go_to_the_right_phases(native_dev, monkeypatch):  # noqa: F811
    """`only` picks node names per phase (a phase with none is left out); start_at goes to the first phase, stop_at
    to the last."""
    from mmlab import calib
    calls = []
    monkeypatch.setattr(calib, "run", fake(calls))
    autocal.autocal(LiveCtx(native_dev), ladder="qubit,storage", only="M1-S4.seed,M1-S4.spec", storage_mode="4")
    assert [c[0] for c in calls] == ["storage"] and calls[0][1]["only"] == "M1-S4.seed,M1-S4.spec"
    calls.clear()
    autocal.autocal(LiveCtx(native_dev), ladder="qubit,storage", start_at="t1", stop_at="M1-S4.chevron",
                    storage_mode="4")
    (p0, k0), (p1, k1) = calls
    assert (p0, k0.get("start_at"), k0.get("stop_at")) == ("qubit", "t1", None)
    assert (p1, k1.get("start_at"), k1.get("stop_at")) == ("storage", None, "M1-S4.chevron")


def test_a_stopped_readout_graph_on_mock_zeros_stops_the_job(native_dev):  # noqa: F811
    """No fake: mock zeros, the readout node cannot fit the shots; after its recoveries the graph stops and no later
    phase runs."""
    ctx = LiveCtx(native_dev)
    out = autocal.autocal(ctx, ladder="readout,storage")
    assert out["ok"] is False and out["error"].startswith("phase readout")
    assert ctx.saved and {s["name"] for s in ctx.saved} == {"node.readout"} and ctx.params == []
    assert len(out["phases"]) == 1 and out["phases"][0]["stopped"] == "readout"
