"""mmlab.autocal: the autocal ladder as a labdev job on a fake ctx and the v2 mock soc (backend sim)."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.autocal import Phase, Step
from mmlab import autocal, jobs
from mmlab.autocal import UnportedExperiment, port_class
from mmlab.station import LabdevStation
from tests.labdev.test_mmlab_jobs import FakeCtx, dev  # noqa: F401  (the fixture)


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
    phases = autocal.select(autocal.default_phases(st), ladder="readout,qubit", steps="qubit.ge_*",
                            overrides={"*": {"reps": 7}, "qubit.ge_spec": {"reps": 9}})
    assert [p.name for p in phases] == ["qubit"]
    names = [s.name for s in phases[0].steps]
    assert names == ["qubit.ge_spec", "qubit.ge_ramsey", "qubit.ge_amprabi", "qubit.ge_ramsey_fine"]
    assert phases[0].steps[0].kwargs(st)["reps"] == 9 and phases[0].steps[1].kwargs(st)["reps"] == 7
    with pytest.raises(ValueError, match="no step matches"):
        autocal.select(autocal.default_phases(st), ladder="readout", steps="qubit.ge_spec")
    with pytest.raises(ValueError, match="unknown phase"):
        autocal.select(autocal.default_phases(st), ladder="readout,qbit")


# ------------------------------------------------------------------------------------------------ the job
def test_zero_data_stops_cleanly(dev):  # noqa: F811
    """Mock zeros: the resonator scan is report-only (passes), the single shot cannot calibrate -> the ladder stops
    there; both steps are labdev runs, nothing is written back, the job is done but not ok."""
    ctx = Ctx(dev)
    out = jobs.autocal(ctx, ladder="readout,qubit", overrides='{"*": {"reps": 10}}')
    assert [s["name"] for s in ctx.saved] == ["autocal.readout.res_spec", "autocal.readout.single_shot"]
    res, ss = ctx.saved
    assert res["result"]["ok"] is True and res["data"]["avgi"].shape == (250,) and res["figure"][:4] == b"\x89PNG"
    assert res["cfg"]["port"] == "mmlab.experiments.single_qubit.resonator_spectroscopy:ResonatorSpectroscopyExperiment"
    assert ss["result"]["ok"] is False and ss["result"]["reason"]
    assert ctx.params == []
    assert out["ok"] is False and out["error"].startswith("stopped at readout.single_shot")
    assert [s["ok"] for s in out["steps"]] == [True, False] and out["steps"][0]["run"] == "run1"
    assert out["n_planned"] == 13 and ctx.progressed[-1] == (2, 13)


def test_readout_and_qubit_ge_ladder(dev):  # noqa: F811
    """A short ladder on toy data: single shot (g and e blobs) and ge spectroscopy (a line 3 MHz above f_ge) pass and
    write their values back after their run; the ge Ramsey sees noise, fails its check and stops the ladder."""
    st0 = LabdevStation.offline()
    f_ge = float(st0.hardware_cfg.device.qubit.f_ge[0])
    xpts = f_ge - 50 + 0.1 * np.arange(1000)
    st = station_with(toy((250, None),                                # readout.res_spec: zeros, one acquisition per point
                          blob((-20.0, 0.0)), blob((12.0, 0.0), seed=3),  # readout.single_shot: g, e
                          line(xpts, f_ge + 3.0),                     # qubit.ge_spec
                          noise()))                                   # qubit.ge_ramsey
    ctx = Ctx(dev)
    out = autocal.autocal(ctx, ladder="readout,qubit", stop_at="qubit.ge_amprabi", station=st,
                          overrides={"*": {"reps": 20}, "readout.single_shot": {"reps": 2000}})
    names = [s["name"] for s in ctx.saved]
    assert names == ["autocal.readout.res_spec", "autocal.readout.single_shot", "autocal.qubit.ge_spec",
                     "autocal.qubit.ge_ramsey"], out
    ok = [s["result"]["ok"] for s in ctx.saved]
    assert ok == [True, True, True, False], [s["result"].get("reason") for s in ctx.saved]
    assert out["ok"] is False and "qubit.ge_ramsey" in out["error"]

    params = {k: (v, run) for _, k, v, run in ctx.params}
    v, run = params["mm.hardware.device.qubit.f_ge"]
    assert run == "run3" and v[0] == pytest.approx(f_ge + 3.0, abs=0.1)
    assert all(t == "" for t, *_ in ctx.params)
    ro = [k for k, (_, run) in params.items() if k.startswith("mm.hardware.device.readout.")]
    assert ro and all(params[k][1] == "run2" for k in ro), params
    assert "mm.hardware.device.readout.threshold" in ro
    # the failed step wrote nothing; the in-memory station holds the passed values only
    assert not any(run == "run4" for _, _, _, run in ctx.params)
    assert out["steps"][2]["updated"] == ["mm.hardware.device.qubit.f_ge"]
    assert ctx.saved[2]["result"]["changes"][0]["label"] == "qubit f_ge" and ctx.saved[2]["figure"][:4] == b"\x89PNG"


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
    import tempfile
    from pathlib import Path
    vals = dict(dev["mm"], storage_swap_csv=text)
    cfg = config.from_values({"mm": vals}, dev["mm_hw"], Path(tempfile.mkdtemp()))
    assert cfg.device.storage._ds_storage.get_freq("M1-S1") == pytest.approx(1234.5)


def test_unported_step_stops_the_ladder(dev, monkeypatch):  # noqa: F811
    from experiments.autocal._core import Outcome
    phases = [Phase("qubit", [
        Step("qubit.res", "ResonatorSpectroscopyExperiment", dict(expts=5, reps=5, relax_delay=50, pulse_e=False,
             pulse_f=False, pulse_cavity=False, cavity_pulse=[4984.37, 800, 2, 0], qubit=0, start=749.0, step=0.01),
             lambda s: {}, lambda s, e, kw: Outcome(ok=True)),
        Step("qubit.new", "single_qubit.nowhere.NoSuchPortExperiment", {}, lambda s: {}, lambda s, e, kw: Outcome(ok=True)),
        Step("qubit.after", None, {}, lambda s: {}, lambda s, e, kw: Outcome(ok=True)),
    ])]
    monkeypatch.setattr(autocal, "default_phases", lambda station, **k: phases)
    ctx = Ctx(dev)
    out = autocal.autocal(ctx, ladder="qubit")
    assert out["unported"] == ["single_qubit.nowhere.NoSuchPortExperiment"]
    assert [s["name"] for s in ctx.saved] == ["autocal.qubit.res", "autocal.qubit.new"]
    bad = ctx.saved[1]["result"]
    assert bad["ok"] is False and "UnportedExperiment" in bad["reason"] and "NoSuchPortExperiment" in bad["reason"]
    assert out["ok"] is False and "NoSuchPortExperiment" in out["error"]
