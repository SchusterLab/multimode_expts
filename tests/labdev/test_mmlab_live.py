"""Live previews: an MMProgramV2 acquisition inside mmlab.jobs.live_preview sends its running average to ctx.live."""
import numpy as np
import pytest

from mmlab import base
from mmlab.jobs import live_preview, live_x, make, experiment_class
from mmlab.station import LabdevStation


class _Stream:
    def __init__(self, meta):
        self.meta, self.sent = meta, []

    def replace(self, x, note="", **series):
        self.sent.append((np.asarray(x), note, {k: np.asarray(v) for k, v in series.items()}))


class _Ctx:
    def __init__(self):
        self.streams = []

    def live(self, name, kind="1d", **meta):
        s = _Stream(dict(meta, name=name, kind=kind))
        self.streams.append(s)
        return s


RABI = dict(qubits=[0], reps=20, rounds=3, start=0, step=400, expts=11, checkEF=False, checkZZ=False,
            pulse_type="gauss", sigma_test=0.035, prepulse=False, postpulse=False, gate_based=False,
            single_shot=False, user_defined_freq=[False, 0], normalize=False, relax_delay=50)


@pytest.fixture(scope="module")
def station():
    return LabdevStation.offline()


def test_rabi_rounds_are_previewed(station):
    e = make(station, experiment_class("single_qubit.amplitude_rabi:AmplitudeRabiExperiment"), RABI)
    ctx = _Ctx()
    with live_preview(ctx, e.cfg.expt, "AmplitudeRabi"):
        assert base.LIVE is not None
        e.acquire()
    assert base.LIVE is None
    assert len(ctx.streams) == 1
    s = ctx.streams[0]
    assert s.meta["show"] == ["amplitude", "phase"] and s.meta["name"] == "AmplitudeRabi"
    notes = [n for _, n, _ in s.sent]
    assert [n for n in notes if n.startswith("round")] == ["round 1/3", "round 2/3", "round 3/3"]
    x, _, y = s.sent[-1]
    assert np.allclose(x, 400 * np.arange(11)) and y["I"].shape == (11,) and set(y) == {"I", "Q"}
    # the last preview is the experiment's own result
    assert np.allclose(y["I"], np.asarray(e.data["avgi"]).ravel()) and np.allclose(y["Q"], np.asarray(e.data["avgq"]).ravel())


def test_no_live_without_ctx_live_or_when_off(station):
    e = make(station, experiment_class("single_qubit.amplitude_rabi:AmplitudeRabiExperiment"), dict(RABI, rounds=1))
    with live_preview(object(), e.cfg.expt, "x"):
        assert base.LIVE is None
        e.acquire()
    ctx = _Ctx()
    with live_preview(ctx, dict(e.cfg.expt, live=False), "x"):
        assert base.LIVE is None


def test_a_failing_sink_never_stops_the_acquisition(station):
    e = make(station, experiment_class("single_qubit.amplitude_rabi:AmplitudeRabiExperiment"), RABI)

    class Bad(_Ctx):
        def live(self, *a, **k):
            raise RuntimeError("store down")
    with live_preview(Bad(), e.cfg.expt, "x"):
        e.acquire()
    assert np.asarray(e.data["avgi"]).size == 11


def test_live_x():
    assert np.allclose(live_x(dict(start=1, step=0.5, expts=3), 3)[0], [1, 1.5, 2])
    assert np.allclose(live_x(dict(start=1, step=0.5, expts=3), 4)[0], np.arange(4))


RES = dict(reps=5, step=0.1, expts=6, qubit=0, start=749.0, pulse_e=False, pulse_f=False, frequency=750.5,
           relax_delay=10, cavity_pulse=[4984.37, 800, 2, 0], pulse_cavity=False)


def test_point_by_point_experiment_is_one_stream(station):
    """Resonator spectroscopy acquires one program per frequency: one preview stream, a point per frequency."""
    e = make(station, experiment_class("single_qubit.resonator_spectroscopy:ResonatorSpectroscopyExperiment"), RES)
    ctx = _Ctx()
    with live_preview(ctx, e.cfg.expt, "ResonatorSpectroscopy"):
        e.acquire()
    assert len(ctx.streams) == 1
    x, note, y = ctx.streams[0].sent[-1]
    assert np.allclose(x, 749.0 + 0.1 * np.arange(6)) and y["I"].shape == (6,) and note == "point 6 of 6"
    assert np.allclose(y["I"], np.asarray(e.data["avgi"]).ravel())


def test_sweep_points_go_to_a_live_stream():
    from mmlab.sequential import _OnStation

    class S:
        def __init__(self):
            self.sent = []

        def append(self, x, **series):
            self.sent.append((x, series))

    opened = {}

    def live(name, kind="1d", **meta):
        opened[name] = S()
        return opened[name]

    o = _OnStation.__new__(_OnStation)
    o.live, o.live_streams, o.log = live, {}, print
    o.live_point("fidelity, pump -10 dBm", 5.0, "JPA current (mA)", fidelity=0.9, contrast=3.0)
    o.live_point("fidelity, pump -10 dBm", 5.25, "JPA current (mA)", fidelity=0.95, contrast=3.5)
    s = opened["fidelity, pump -10 dBm"]
    assert s.sent == [([5.0], {"fidelity": [0.9], "contrast": [3.0]}), ([5.25], {"fidelity": [0.95], "contrast": [3.5]})]
    o.live = lambda *a, **k: 1 / 0                 # a failing preview turns itself off, the sweep goes on
    o.live_streams = {}
    o.live_point("x", 1, "x", y=1)
    assert o.live is None
