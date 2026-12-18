"""mmlab.jobs on a fake labdev ctx (the engine's interface: device, instruments, save, set_param), backend sim."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.qsim.mbr_campaign import pinned_config_set
from mmlab import config, jobs
from mmlab.station import LabdevStation, NotV2


class FakeBench:
    def __init__(self, inst=None):
        self.inst = inst or {}

    def role(self, role):
        return []


class FakeCtx:
    setup = "bf5sim"

    def __init__(self, dev):
        self.dev, self.instruments, self.saved, self.params = dev, FakeBench(), [], []

    def device(self):
        return self.dev

    def set_param(self, key, value, target=None):
        self.params.append((target, key, value))

    def save(self, name, data, result, cfg=None, title=None, figure=None, axes=None):
        self.saved.append(dict(name=name, data=data, result=result, cfg=cfg, title=title, figure=figure))
        return 1


@pytest.fixture(scope="module")
def dev():
    values = config.values_from_files(**pinned_config_set())
    wiring = config.pinned().hw.soc
    return dict(backend={"type": "sim"}, mm_hw=dict(wiring), **values)


def test_values_round_trip(dev, tmp_path):
    a = config.from_values(dev, dev["mm_hw"])
    b = config.pinned()
    assert a.device.qubit.f_ge == b.device.qubit.f_ge
    assert a.hw.soc.dacs.qubit.ch == b.hw.soc.dacs.qubit.ch == [2]
    assert a.device.storage._ds_storage.get_freq("M1-S1") == b.device.storage._ds_storage.get_freq("M1-S1")


def bump_pi_gain(station, expt):
    station.hardware_cfg.device.qubit.pulses.pi_ge.gain = [1234]


def test_amplitude_rabi_job(dev):
    ctx = FakeCtx(dev)
    expt = dict(qubits=[0], reps=10, rounds=1, start=0, step=200, expts=21, checkEF=False, checkZZ=False,
                pulse_type="gauss", sigma_test=0.035, prepulse=False, postpulse=False, gate_based=False,
                single_shot=False, user_defined_freq=[False, 0], normalize=False)
    result = jobs.run(ctx, "single_qubit.amplitude_rabi:AmplitudeRabiExperiment", expt, analyze=False,
                      postprocess="tests.labdev.test_mmlab_jobs:bump_pi_gain")
    (run,) = ctx.saved
    assert run["figure"] and run["figure"][:4] == b"\x89PNG", "display() of the inherited v1 class made no figure"
    assert run["name"] == "AmplitudeRabi" and run["data"]["avgi"].shape == (21,)
    assert np.allclose(run["data"]["xpts"][[0, -1]], [0, 4000])
    # AmplitudeRabi has a trust rule (experiments/trust.py); without analyze() the run is not trusted, and says why
    assert result["ok"] is False and result["trust"].startswith("not analyzed")
    assert ctx.params == [("", "mm.hardware.device.qubit.pulses.pi_ge.gain", [1234])]
    assert run["cfg"]["v2_wiring"]["source"] == "setup description"


def test_amplitude_rabi_job_trust_reason(dev):
    """With analyze(), ok and trust come from the rule of fitting.rabi.fit_amplitude_rabi: the simulator gives no
    Rabi oscillation, so the run is not trusted and the stored trust field names the failed check."""
    ctx = FakeCtx(dev)
    expt = dict(qubits=[0], reps=10, rounds=1, start=0, step=200, expts=21, checkEF=False, checkZZ=False,
                pulse_type="gauss", sigma_test=0.035, prepulse=False, postpulse=False, gate_based=False,
                single_shot=False, user_defined_freq=[False, 0], normalize=False)
    result = jobs.run(ctx, "single_qubit.amplitude_rabi:AmplitudeRabiExperiment", expt, analyze=True)
    assert result["ok"] is False
    assert result["trust"] and "no trust rule" not in result["trust"] and not result["trust"].startswith("not analyzed")
    assert "rabi_ok" in result and result["rabi_ok"] == 0.0


def test_refuses_v1_board(dev, monkeypatch):
    class Box:
        def board(self):
            return self

        def connect(self):
            import json
            from qick import QickConfig
            from mmlab import hw
            return object(), QickConfig(json.loads(hw.V1_SNAPSHOT.read_text()))

    ctx = FakeCtx(dict(dev, backend={"type": "pyro"}))
    ctx.instruments.role = lambda r: [Box()]
    with pytest.raises(NotV2):
        LabdevStation.from_ctx(ctx)


def test_offline_station_sources():
    st = LabdevStation.offline()
    st.yoko_coupler.ramp_current(0.5e-3)
    assert st.is_mock and st.im[st.hardware_cfg.aliases.soc] is not None


def test_sources_go_through_labdev_drivers(tmp_path, monkeypatch):
    """The station's sources write through labdev's drivers (simulated twins), so the setup's limits apply."""
    pytest.importorskip("labdev_drivers")
    monkeypatch.setenv("LABDEV_DRIVERS_STATE", str(tmp_path))
    from labdev_drivers.signalcore_sc5511a import SC5511A
    from labdev_drivers.yokogawa_gs200 import YokogawaGS200
    from mmlab.station import FluxSource, Pump
    f = FluxSource(YokogawaGS200("yoko_coupler", "sim:yoko_coupler", slew={"level": 1e-3},
                                 limits={"max_abs_level": {"voltage": 0.1, "current": 1e-3}}), "yoko_coupler")
    f.set_mode("current"); f.output_on(); f.ramp_current(0.5e-3)
    assert f.get_current() == pytest.approx(0.5e-3)
    with pytest.raises(ValueError, match="max_abs_level"):
        f.ramp_current(2e-3)
    p = Pump(SC5511A("jpa_pump", dll="sim:", serial="10001E48", limits={"max_power": -5}), "jpa_pump")
    p.set_power(-11.67)
    with pytest.raises(ValueError, match="max_power"):
        p.set_power(0)


def test_seed_survives_labdev_store():
    """labdev stores one value per leaf (config import) and rebuilds the tree in Worker.device(): the seed's native
    keys must come back exact, and the ports must get the pinned set's cfg from them."""
    pytest.importorskip("labdev")
    from labdev.config import _leaves
    from mmlab import legacy, seed
    from mmlab.core.device import is_native, values_of
    doc = seed.setup_doc(sim=True)
    flat = {t: dict(_leaves(sub)) for t, sub in doc["targets"].items()}
    assert flat == legacy.native(config.pinned())
    dev = labdev_device({k: v for k, v in doc.items() if k != "targets"}, flat)
    assert is_native(dev) and values_of(dev) == flat
    assert legacy.mismatches(config.pinned(), legacy.to_v1(values_of(dev), doc["mm_hw"])) == []


def test_coupler_set_before_each_job_as_the_worker(tmp_path, monkeypatch):
    """set_coupler_for: expt.coupler_current, else hw.yoko_coupler.current; avoid_yoko skips; the setup's limit holds."""
    pytest.importorskip("labdev_drivers")
    monkeypatch.setenv("LABDEV_DRIVERS_STATE", str(tmp_path))
    from labdev_drivers.yokogawa_gs200 import YokogawaGS200
    from mmlab.station import FluxSource
    st = LabdevStation.offline()
    st.yoko_coupler = FluxSource(YokogawaGS200("yoko_coupler", "sim:yoko_coupler", slew={"level": 2e-3},
                                               limits={"max_abs_level": {"voltage": 0.0, "current": 1.95e-3}}),
                                 "yoko_coupler")
    st.yoko_coupler.inst.set("range", 0.01)
    assert st.set_coupler_for({}) == pytest.approx(float(st.hardware_cfg.hw.yoko_coupler.current))
    assert st.yoko_coupler.get_current() == pytest.approx(float(st.hardware_cfg.hw.yoko_coupler.current))
    assert st.set_coupler_for({"coupler_current": 0.3e-3}) == pytest.approx(0.3e-3)
    assert st.set_coupler_for({"coupler_current": 1.9e-3, "avoid_yoko": True}) is None
    assert st.yoko_coupler.get_current() == pytest.approx(0.3e-3)
    with pytest.raises(ValueError, match="max_abs_level"):
        st.set_coupler_for({"coupler_current": 2.5e-3})
    with pytest.raises(ValueError, match="really high"):
        st.set_coupler_for({"coupler_current": 0.5})


def test_board_busy_check():
    """mm_busy_check: refuse while the multimode worker runs or has queued jobs, or its server does not answer."""
    from mmlab.station import BoardBusy, check_board_free
    spec = {"job_server": "http://192.168.137.26:8000"}
    assert "no busy check" in check_board_free(None)
    assert "idle" in check_board_free(spec, get=lambda u: {"running_job": None, "total_pending": 0})
    with pytest.raises(BoardBusy, match="running job j1"):
        check_board_free(spec, get=lambda u: {"running_job": {"job_id": "j1", "experiment_class": "X", "user": "a"},
                                              "total_pending": 0})
    with pytest.raises(BoardBusy, match="2 multimode job"):
        check_board_free(spec, get=lambda u: {"running_job": None, "total_pending": 2})

    def down(u):
        raise OSError("connection refused")
    with pytest.raises(BoardBusy, match="did not answer"):
        check_board_free(spec, get=down)
    assert "allowed" in check_board_free({**spec, "unreachable": "allow"}, get=down)


TRUSTED_PORTS = ["single_qubit.single_shot:HistogramExperiment", "single_qubit.amplitude_rabi:AmplitudeRabiExperiment",
                 "single_qubit.t2_ramsey:RamseyExperiment", "single_qubit.t2_cavity_mode:CavityModeRamseyExperiment",
                 "single_qubit.t2_cavity_displacement:CavityDisplacementRamseyExperiment",
                 "single_qubit.t1:T1Experiment", "single_qubit.t1_cavity_mode:CavityModeT1Experiment",
                 "single_qubit.pulse_probe_spectroscopy:PulseProbeSpectroscopyExperiment",
                 "single_qubit.pulse_probe_f0g1_spectroscopy:PulseProbeF0g1SpectroscopyExperiment",
                 "single_qubit.resonator_spectroscopy:ResonatorSpectroscopyExperiment",
                 "single_qubit.length_rabi_f0g1_general:LengthRabiGeneralF0g1Experiment"]


@pytest.mark.parametrize("spec", TRUSTED_PORTS)
def test_ports_inherit_the_trust_rule(spec):
    """mmlab.jobs.run stores ok = cls.trusted(expt): the ports get trusted() / trust_reason() from the v1 class
    (experiments/trust.py), and the v1 analyze() that sets trust_result (no port overrides analyze)."""
    from experiments.trust import TrustRule
    cls = jobs.experiment_class(spec)
    assert issubclass(cls, TrustRule) and callable(getattr(cls, "trusted", None))
    assert "analyze" not in vars(cls), "a port that overrides analyze() must set trust_result itself"


# ---- a configuration with native keys (mmlab/core/keys.py, mmlab/legacy.py) ---------------------------------------
def labdev_device(static: dict, doc: dict) -> dict:
    """What labdev's worker gives a job as ctx.device() (labdev/worker.py Worker.device): the setup, each value nested
    by the dots of its key, target "" at the top, the other targets under targets_key."""
    import copy
    out = copy.deepcopy(static)
    for target, kv in doc.items():
        for key, value in kv.items():
            node = out.setdefault(static.get("targets_key", "targets"), {}).setdefault(target, {}) if target else out
            *path, last = key.split(".")
            for k in path:
                node = node.setdefault(k, {})
            node[last] = value
    return out


@pytest.fixture(scope="module")
def native_dev():
    from mmlab import legacy
    cfg = config.pinned()
    doc = legacy.native(cfg)
    doc[""].update({f"mm.{k}": None for k in ("storage_swap_csv", "floquet_swap_csv")})   # retired v1 values
    return labdev_device(dict(backend={"type": "sim"}, mm_hw=dict(cfg.hw.soc), targets_key="targets"), doc)


def test_native_configuration_gives_the_ports_the_same_cfg(native_dev, dev):
    a, b = LabdevStation.from_ctx(FakeCtx(native_dev)), LabdevStation.from_ctx(FakeCtx(dev))
    assert a.native and not b.native
    assert a.plain_cfg() == b.plain_cfg()
    assert a.ds_storage.df.drop(columns="last_update").equals(b.ds_storage.df.drop(columns="last_update"))


def test_amplitude_rabi_job_on_native_keys(native_dev):
    ctx = FakeCtx(native_dev)
    expt = dict(qubits=[0], reps=10, rounds=1, start=0, step=200, expts=21, checkEF=False, checkZZ=False,
                pulse_type="gauss", sigma_test=0.035, prepulse=False, postpulse=False, gate_based=False,
                single_shot=False, user_defined_freq=[False, 0], normalize=False)
    result = jobs.run(ctx, "single_qubit.amplitude_rabi:AmplitudeRabiExperiment", expt, analyze=False,
                      postprocess="tests.labdev.test_mmlab_jobs:bump_pi_gain")
    (run,) = ctx.saved
    assert run["data"]["avgi"].shape == (21,)
    assert ctx.params == [("q", "qubit.pi_gain", 1234 / 32766)]
    assert result["updated"] == ["q:qubit.pi_gain"]


def bump_swap(station, expt):
    station.ds_storage.update_freq("M1-S3", 700.25)
    station.hardware_cfg.device.manipulate.kerr[0] = -0.004


def test_native_write_back_of_a_dataset_cell_and_a_list_element(native_dev):
    ctx = FakeCtx(native_dev)
    expt = dict(qubits=[0], reps=10, rounds=1, start=0, step=200, expts=5, checkEF=False, checkZZ=False,
                pulse_type="gauss", sigma_test=0.035, prepulse=False, postpulse=False, gate_based=False,
                single_shot=False, user_defined_freq=[False, 0], normalize=False)
    jobs.run(ctx, "single_qubit.amplitude_rabi:AmplitudeRabiExperiment", expt, analyze=False,
             postprocess="tests.labdev.test_mmlab_jobs:bump_swap")
    assert ctx.params == [("M1", "kerr", -0.004), ("M1-S3", "swap.freq", 700.25)]
