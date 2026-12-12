"""mmlab.sequential: the v1 sequential sweeps on a LabdevStation whose sources are labdev's simulated drivers,
through the job entry mmlab.jobs:sequential (FakeCtx as in test_mmlab_jobs)."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.qsim.mbr_campaign import pinned_config_set
from mmlab import config, jobs
from mmlab.station import LabdevStation

pytest.importorskip("labdev_drivers")


def noisy(n, reads, _rng=np.random.default_rng(1)):
    return [_rng.normal(100, 30, size=(n * nr, 2)) for nr in reads]


class FakeBench:
    def __init__(self, inst=None):
        self.inst = inst or {}

    def role(self, role):
        return []


class FakeCtx:
    setup = "bf5sim"

    def __init__(self, dev, inst):
        self.dev, self.instruments, self.saved, self.params = dev, FakeBench(inst), [], []

    def device(self):
        return self.dev

    def set_param(self, key, value, target=None):
        self.params.append((target, key, value))

    def save(self, name, data, result, cfg=None, title=None, figure=None, axes=None):
        self.saved.append(dict(name=name, data=data, result=result, cfg=cfg, title=title, figure=figure))
        return len(self.saved)


@pytest.fixture(scope="module")
def dev():
    values = config.values_from_files(**pinned_config_set())
    return dict(backend={"type": "sim"}, mm_hw=dict(config.pinned().hw.soc), **values)


@pytest.fixture
def drivers(tmp_path, monkeypatch):
    """The BF5 sources as labdev's simulated twins, with BF5's limits (fast slews: the tests are not about ramp time).
    jpa_flux has a 10 mA limit here; `no_jpa_limits` gives it none, as devices/bf5.yaml does today."""
    monkeypatch.setenv("LABDEV_DRIVERS_STATE", str(tmp_path / "state"))
    from labdev_drivers.signalcore_sc5511a import SC5511A
    from labdev_drivers.yokogawa_gs200 import YokogawaGS200

    def make(jpa_limits=True):
        c = YokogawaGS200("yoko_coupler", "sim:yoko_coupler", slew={"level": 0.05},
                          limits={"max_abs_level": {"voltage": 0.0, "current": 1.95e-3}})
        j = YokogawaGS200("yoko_jpa", "sim:yoko_jpa", slew={"level": 0.05},
                          limits={"max_abs_level": {"voltage": 0.0, "current": 1.0e-2}} if jpa_limits else None)
        p = SC5511A("jpa_pump", dll="sim:", serial="10001E48", settle=0, limits={"max_power": -5})
        for y in (c, j):
            y.set("range", 0.01)
        return {"yoko_coupler": c, "yoko_jpa": j, "jpa_pump": p}
    return make


def station_for(ctx, tmp_path, respond=noisy):
    st = LabdevStation.from_ctx(ctx, workdir=tmp_path / "work")
    st.im[st.hardware_cfg.aliases.soc].respond = respond
    return st


def writes(inst) -> dict:
    """The sources' state now: what a refused sweep must not have changed."""
    return {n: dict(i.state) for n, i in inst.items()}


# ---------------------------------------------------------------------------------------------- coupler sweep
def test_coupler_current_sweep_end_to_end(dev, drivers, tmp_path):
    inst = drivers()
    ctx = FakeCtx(dev, inst)
    st = station_for(ctx, tmp_path)
    out = jobs.sequential(ctx, "dc_flux_sweep", station=st,
                          sweep={"curr_start": -0.5e-3, "curr_stop": 0.5e-3, "curr_expts": 3, "cavity_name": "manipulate",
                                 "expts": 4, "reps": 5})
    assert out["n_runs"] == 3 and len(ctx.saved) == 3                    # one labdev run per point, as v1's files
    assert [r["result"]["coupler_current_A"] for r in ctx.saved] == pytest.approx([-0.5e-3, 0.0, 0.5e-3])
    assert all(r["name"] == "sequential.dc_flux_sweep" for r in ctx.saved)
    assert ctx.saved[0]["cfg"]["expt"]["cavity_name"] == "manipulate"
    assert ctx.saved[0]["data"]["avgi"].shape == (4,)
    assert len([f for f in out["files"] if f.endswith(".h5")]) == 3
    assert inst["yoko_coupler"].state["level"] == pytest.approx(0.0)       # where v1 leaves it
    assert inst["yoko_coupler"].state["function"] == "current" and inst["yoko_coupler"].state["output"]


def test_coupler_sweep_in_mA_leaves_v1_end_current(dev, drivers, tmp_path):
    """manipulate_dc_flux_sweep: points in mA, expt.current recorded, v1's relax_delay 400, left at 0.32 mA.
    The repo's ParityFreqExperiment defaults have no `qubits` (v1's MM_base fails on them as the port does), so the
    test gives its own exp_param_file, as a notebook would."""
    import yaml
    from mmlab.sequential import load_params
    params = load_params()
    params["ParityFreqExperiment"]["qubits"] = [0]
    f = tmp_path / "experiment_config.yml"
    f.write_text(yaml.safe_dump(params))
    inst = drivers()
    ctx = FakeCtx(dev, inst)
    out = jobs.sequential(ctx, "manipulate_dc_flux_sweep", station=station_for(ctx, tmp_path), exp_param_file=str(f),
                          flux_start=-0.4, flux_stop=0.4, flux_expts=2, start=4970, stop=4971, step=0.5, reps=2)
    assert out["n_runs"] == 2
    assert [r["cfg"]["expt"]["current"] for r in ctx.saved] == pytest.approx([-0.4, 0.4])
    assert [r["result"]["coupler_current_A"] for r in ctx.saved] == pytest.approx([-0.4e-3, 0.4e-3])
    assert inst["yoko_coupler"].state["level"] == pytest.approx(0.32e-3)


def test_cavity_t1_sweep_as_v1(dev, drivers, tmp_path):
    """cavity_t1_dc_flux_sweep: v1's f0g1 formula per point; v1 passes a 3-element f0g1_param that T1CavityExperiment
    (v1 and port) cannot play, so the first point fails as on v1, after the coupler was set."""
    from mmlab.sequential import COUPLER_SWEEPS, load_params
    s = load_params()["T1CavityExperiment_DC_sweep"]
    e = {}
    list(COUPLER_SWEEPS["cavity_t1_dc_flux_sweep"].update({}, s, e, 0, 0.4))
    a, b, c = s["f0g1_freq_fit_param"]
    want = a + b / (np.sqrt(abs(np.cos(np.pi * (0.4 - s["sweet_spot"]) / s["period"]))) + c)
    assert e["f0g1_param"] == pytest.approx([want, s["f0g1_gain"], s["f0g1_pi"]])
    inst = drivers()
    ctx = FakeCtx(dev, inst)
    with pytest.raises(ValueError, match="f0g1_param must be"):
        jobs.sequential(ctx, "cavity_t1_dc_flux_sweep", station=station_for(ctx, tmp_path),
                        flux_start=-0.4, flux_stop=0.4, flux_expts=2, expts=3, reps=2)
    assert inst["yoko_coupler"].state["level"] == pytest.approx(-0.4e-3)


@pytest.mark.parametrize("name,sweep", [
    ("dc_flux_sweep", {"curr_start": -1e-3, "curr_stop": 2.5e-3, "curr_expts": 8}),         # A
    ("cavity_t1_dc_flux_sweep", {"flux_start": -1.25, "flux_stop": 2.0, "flux_expts": 31}),  # mA, past 1.95 mA
])
def test_coupler_sweep_out_of_limits_refused_before_any_write(dev, drivers, tmp_path, name, sweep):
    from mmlab.sequential import SweepRefused
    inst = drivers()
    ctx = FakeCtx(dev, inst)
    st = station_for(ctx, tmp_path)
    before = writes(inst)
    with pytest.raises(SweepRefused, match=r"above this setup's limit 1\.95 mA; nothing was written"):
        jobs.sequential(ctx, name, station=st, sweep=sweep)
    assert writes(inst) == before and not ctx.saved


def test_coupler_end_current_is_checked(dev, drivers, tmp_path):
    """v1 leaves manipulate_dc_flux_sweep at 0.32 mA: that write is part of the sweep's range too."""
    from mmlab.sequential import CouplerSweepRun, SweepRefused, check_currents
    inst = drivers()
    inst["yoko_coupler"].max_abs_level["current"] = 0.3e-3
    ctx = FakeCtx(dev, inst)
    run = CouplerSweepRun(station_for(ctx, tmp_path), "manipulate_dc_flux_sweep")
    run.loaded[run.spec.section].update(flux_start=-0.1, flux_stop=0.1, flux_expts=3)
    with pytest.raises(SweepRefused, match="0.32 mA"):
        run.check()
    with pytest.raises(SweepRefused, match="no such source"):
        st = run.station
        from mmlab.station import _Missing
        st.yoko_coupler = _Missing("coupler flux source", "not in mm_instruments")
        check_currents(st, "yoko_coupler", "coupler flux", [0.0])


# ---------------------------------------------------------------------------------------------- JPA sweeps
HIST = dict(reps=20, check_f=False, prepulse=False, gate_based=False, active_reset=False)


def test_jpa_current_sweep_end_to_end(dev, drivers, tmp_path):
    inst = drivers()
    ctx = FakeCtx(dev, inst)
    st = station_for(ctx, tmp_path)
    out = jobs.sequential(ctx, "histogram_jpa_current_sweep", station=st, jpa_current_start=-5.0,
                          jpa_current_stop=-4.0, jpa_current_step=0.5, **HIST)
    (run,) = ctx.saved                                                       # one sweep file -> one labdev run
    assert run["name"] == "sequential.histogram_jpa_current_sweep" and run["result"]["complete"]
    assert run["data"]["jpa_current_sweep"] == pytest.approx([-5.0, -4.5])
    assert run["data"]["fids"].shape == (2,) and run["data"]["Ig"].shape[0] == 2
    assert run["figure"][:4] == b"\x89PNG"
    assert inst["yoko_jpa"].state["level"] == pytest.approx(-4.5e-3)
    assert inst["yoko_jpa"].state["function"] == "current" and inst["yoko_jpa"].state["output"]
    # the coupler was set as the worker sets it before a job
    assert inst["yoko_coupler"].state["level"] == pytest.approx(float(st.hardware_cfg.hw.yoko_coupler.current))
    assert out["files"] and out["files"][0].endswith("histogram_jpa_current_sweep.h5")


def test_jpa_gain_current_sweep_end_to_end(dev, drivers, tmp_path):
    inst = drivers()
    ctx = FakeCtx(dev, inst)
    jobs.sequential(ctx, "histogram_jpa_gain_current_sweep", station=station_for(ctx, tmp_path),
                    jpa_current_start=1.0, jpa_current_stop=1.2, jpa_current_step=0.1,
                    jpa_gain_start=-12, jpa_gain_stop=-11, jpa_gain_step=0.5, avoid_yoko=True, **HIST)
    assert [r["result"]["jpa_gain_dBm"] for r in ctx.saved] == [-12.0, -11.5]    # one sweep file per gain, as v1
    assert all(r["data"]["jpa_current_sweep"] == pytest.approx([1.0, 1.1]) for r in ctx.saved)
    assert inst["jpa_pump"].state["power"] == pytest.approx(-11.5) and inst["jpa_pump"].state["output"]
    assert inst["yoko_coupler"].state.get("output") in (None, False)           # avoid_yoko


@pytest.mark.parametrize("sweep,match", [
    (dict(jpa_current_start=8.0, jpa_current_stop=12.0, jpa_current_step=1.0), "outside v1's bound"),   # v1: +-10 mA
    (dict(jpa_current_start=-5.0, jpa_current_stop=-4.0, jpa_current_step=0.5,
          jpa_gain_start=-8, jpa_gain_stop=-3, jpa_gain_step=1), "above this setup.s max_power"),
])
def test_jpa_sweep_out_of_limits_refused_before_any_write(dev, drivers, tmp_path, sweep, match):
    from mmlab.sequential import SweepRefused
    inst = drivers()
    ctx = FakeCtx(dev, inst)
    st = station_for(ctx, tmp_path)
    before = writes(inst)
    name = "histogram_jpa_gain_current_sweep" if "jpa_gain_start" in sweep else "histogram_jpa_current_sweep"
    with pytest.raises(SweepRefused, match=match):
        jobs.sequential(ctx, name, station=st, **sweep, **HIST)
    assert writes(inst) == before and not ctx.saved


def test_jpa_current_above_setup_limit_and_pump_above_max_power(dev, drivers, tmp_path):
    from mmlab.sequential import SweepRefused, check_powers
    inst = drivers()
    inst["yoko_jpa"].max_abs_level["current"] = 4e-3
    ctx = FakeCtx(dev, inst)
    st = station_for(ctx, tmp_path)
    before = writes(inst)
    with pytest.raises(SweepRefused, match=r"reaches -5 mA .* above this setup's limit 4 mA"):
        jobs.sequential(ctx, "histogram_jpa_current_sweep", station=st, jpa_current_start=-5.0,
                        jpa_current_stop=-4.0, jpa_current_step=0.5, **HIST)
    inst["jpa_pump"].max_power = -10
    with pytest.raises(SweepRefused, match="above this setup's max_power -10 dBm"):
        check_powers(st, [-12, -8])
    assert writes(inst) == before


def test_jpa_flux_refused_without_setup_limits(dev, drivers, tmp_path):
    """devices/bf5.yaml gives yoko_jpa no limits: the sweep is refused before any write (coupler and pump included)."""
    from mmlab.sequential import SweepRefused
    inst = drivers(jpa_limits=False)
    ctx = FakeCtx(dev, inst)
    st = station_for(ctx, tmp_path)
    before = writes(inst)
    with pytest.raises(SweepRefused, match=r"JPA flux \(yoko_jpa\): the setup gives no current limit .*"
                                           r"instruments\.yoko_jpa\.limits\.max_abs_level\.current"):
        jobs.sequential(ctx, "histogram_jpa_gain_current_sweep", station=st, jpa_current_start=-5.0,
                        jpa_current_stop=-4.0, jpa_current_step=0.5, jpa_gain_start=-12, jpa_gain_stop=-11,
                        jpa_gain_step=0.5, **HIST)
    assert writes(inst) == before and not ctx.saved
    with pytest.raises(ValueError, match="max_abs_level"):                    # and the driver itself refuses too
        st.yoko_jpa.set_current(-5e-3)


# ---------------------------------------------------------------------------------------------- RB depth sweep
def test_rb_depth_sweep_one_run_per_depth(dev, drivers, tmp_path, monkeypatch):
    from mmlab import sequential as S
    monkeypatch.setattr(S.MM_DualRailRB, "get_reps", lambda self, depth: 12)      # v1: 2500+ reps per depth
    monkeypatch.setattr(S.MM_DualRailRB, "perform_RB_analysis", lambda self, **kw: None)
    inst = drivers()
    ctx = FakeCtx(dev, inst)
    bs = [1422.66, 10000, 1.1321820731541319, 0.005]
    out = jobs.sequential(ctx, "SingleBeamSplitterRBPostSelection_sweep_depth", station=station_for(ctx, tmp_path),
                          depth_list=[1, 3], variations=1, bs_para=bs, ram_prepulse_strs=None,
                          readout_per_round=1, avoid_yoko=True)
    assert out["n_runs"] == 2 and [r["result"]["rb_depth"] for r in ctx.saved] == [1.0, 3.0]
    assert all(r["name"] == "sequential.SingleBeamSplitterRBPostSelection_sweep_depth" for r in ctx.saved)
    assert len(out["files"]) == 2 and all("SingleBeamSplitterRBPostSelection_sweep_depth" in f for f in out["files"])


def test_unknown_sweep_and_v1_names():
    from mmlab.sequential import COUPLER_SWEEPS, NAMES
    import experiments.sequential_experiment as v1
    assert all(callable(getattr(v1, n)) for n in COUPLER_SWEEPS)
    assert "histogram_jpa_current_sweep" in NAMES
    with pytest.raises(ValueError, match="unknown sequential sweep"):
        jobs.sequential(None, "nope")


def test_f0g1_spectroscopy_coupler_sweep_runs(dev, drivers, tmp_path):
    """manipulate_spectroscopy_dc_flux_sweep (the f0g1-vs-coupler map): v1's relax_delay 1000 is a scalar, while the
    v2 program reads device.readout.relax_delay[q]; every point must still build, run and store (bf5 job cq3bp failed
    at the first point on this)."""
    inst = drivers()
    ctx = FakeCtx(dev, inst)
    out = jobs.sequential(ctx, "manipulate_spectroscopy_dc_flux_sweep", station=station_for(ctx, tmp_path),
                          flux_start=-0.2, flux_stop=0.2, flux_expts=2, start=1960, step=0.4, expts=3, reps=2)
    assert out["n_runs"] == 2
    assert [r["result"]["coupler_current_A"] for r in ctx.saved] == pytest.approx([-0.2e-3, 0.2e-3])
    assert inst["yoko_coupler"].state["level"] == pytest.approx(0.32e-3)
