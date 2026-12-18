"""mmlab.core.timeline: the IR, frames, sweeps and JSON. Pure (no qick): runs in the repo env.

Frame values are checked against numbers worked out by hand (360 * detuning * wait), not against the code."""
import numpy as np
import pytest

from mmlab.core.pulse import Envelope, Pulse, Sweep
from mmlab.core.readout import Readout
from mmlab.core.timeline import (
    Branch,
    LBranch,
    LDelay,
    Lin,
    LPlay,
    Parallel,
    Timeline,
    axis_values,
    branch,
    delay,
    lower,
    measure,
    parallel,
    play,
    raw,
    repeat,
    vz,
)

G = Envelope("gauss", sigma=0.02)
HPI = Pulse("qubit", 3562.6, 0.1, 0.08, G, name="hpi_ge")
PI = Pulse("qubit", 3562.6, 0.2, 0.08, G, name="pi_ge")
RO = Readout(freq=750.0, gain=0.05, length=2.0, trig_offset=0.47, phase=317.5, threshold=-2.6)


def ramsey(det=1.0, n=101):
    w = Sweep(0.0, 10.0, n, "wait")
    return Timeline(play(HPI, "q.ge"), delay(w), play(HPI, "q.ge"), measure(RO), frames={"q.ge": det})


def test_ramsey_phase_follows_the_wait():
    low = lower(ramsey(det=1.0))
    second = [s for s in low.steps if isinstance(s, LPlay)][1].pulse
    # 1 MHz for 10 us: 3600 deg at the last point, 0 at the first
    assert second.phase.at({"wait": 0}, low.axes) == pytest.approx(0.0)
    assert second.phase.at({"wait": 100}, low.axes) == pytest.approx(3600.0)
    assert second.phase.at({"wait": 50}, low.axes) == pytest.approx(1800.0)
    assert low.axes == {"wait": 101}


def test_fixed_delay_and_virtual_z_add_constant_phase():
    tl = Timeline(play(HPI, "q.ge"), delay(0.25), vz("q.ge", 30), play(HPI, "q.ge"), frames={"q.ge": 2.0})
    p = [s for s in lower(tl).steps if isinstance(s, LPlay)][1].pulse
    assert float(p.phase) == pytest.approx(360 * 2.0 * 0.25 + 30)


def test_pulse_without_frame_keeps_its_phase():
    tl = Timeline(delay(1.0), play(HPI.with_(phase=45)), frames={"q.ge": 3.0})
    assert float([s for s in lower(tl).steps if isinstance(s, LPlay)][0].pulse.phase) == 45


def test_echo_frame_from_two_half_waits():
    w = Sweep(0.0, 5.0, 11, "wait")
    tl = Timeline(play(HPI, "f"), delay(w), play(PI), delay(w), play(HPI, "f"), frames={"f": 0.5})
    last = [s for s in lower(tl).steps if isinstance(s, LPlay)][-1].pulse
    assert last.phase.at({"wait": 10}, {"wait": 11}) == pytest.approx(360 * 0.5 * 10.0)


def test_shared_axis_and_two_axes():
    tl = Timeline(play(PI.with_(gain=Sweep(0, 0.5, 21, "amp"))), delay(Sweep(0, 1, 5, "t")),
                  play(PI.with_(freq=Sweep(3500, 3600, 21, "amp"))))
    low = lower(tl)
    assert list(low.axes.items()) == [("amp", 21), ("t", 5)]
    with pytest.raises(ValueError, match="21 points and 5"):
        lower(Timeline(play(PI.with_(gain=Sweep(0, 0.5, 21, "a"))), delay(Sweep(0, 1, 5, "a"))))


def test_time_quantum_snaps_the_step_and_the_frame_follows():
    q = 1 / 399.36
    tl = Timeline(play(HPI, "f"), delay(Sweep(0.0, 0.2 * 100, 101, "w")), play(HPI, "f"), frames={"f": 1.0})
    low = lower(tl, time_quantum=q)
    step = 80 * q                                     # 0.2 us = 79.87 cycles -> 80
    assert axis_values(low, "w")[1] == pytest.approx(step)
    last = [s for s in low.steps if isinstance(s, LPlay)][-1].pulse
    assert last.phase.at({"w": 100}, low.axes) == pytest.approx(360 * 1.0 * 100 * step)
    with pytest.raises(ValueError, match="below half a clock cycle"):
        lower(Timeline(delay(Sweep(0, 0.0005 * 9, 10))), time_quantum=q)


def test_repeat_unrolls_and_reads_are_named():
    tl = Timeline(repeat(3, play(PI), delay(0.01)), measure(RO, "herald"), measure(RO, "m"), measure(RO, "m"))
    low = lower(tl)
    assert sum(isinstance(s, LPlay) for s in low.steps) == 3
    assert sum(isinstance(s, LDelay) for s in low.steps) == 3
    assert low.reads == ["herald", "m", "m2"]


def test_branch_holds_plays_only():
    b = branch(RO, play(PI), name="reset")
    assert isinstance(b, Branch)
    with pytest.raises(TypeError, match="plays only"):
        branch(RO, delay(1.0))
    low = lower(Timeline(b, measure(RO)))
    assert isinstance(low.steps[0], LBranch) and low.reads == ["reset", "m"]


def test_parallel_and_nesting():
    p = parallel(play(PI), measure(RO))
    assert isinstance(p, Parallel)
    with pytest.raises(TypeError):
        parallel(delay(1.0))
    inner = Timeline(play(HPI, "a"), frames={"a": 1.0})
    tl = Timeline(inner, [delay(1.0), None], play(HPI, "a"))
    assert tl.frames == {"a": 1.0} and len(tl) == 3
    with pytest.raises(ValueError, match="two detunings"):
        Timeline(inner, Timeline(frames={"a": 2.0}))


def test_undeclared_frame_and_gauss_length_sweep_refused():
    with pytest.raises(ValueError, match="does not declare"):
        lower(Timeline(play(HPI, "nope")))
    with pytest.raises(ValueError, match="Gaussian"):
        lower(Timeline(play(PI.with_(length=Sweep(0.01, 0.1, 5)))))


def test_lin_arithmetic():
    a = Lin.of(Sweep(1.0, 3.0, 3, "x"))
    b = a + 2 + a * 0.5
    assert b.at({"x": 2}, {"x": 3}) == pytest.approx(3 + 2 + 1.5)
    assert np.allclose(b.values("x", 3), [3.5, 5.0, 6.5])
    with pytest.raises(TypeError):
        float(a)


def _fn(prog):
    return None


def test_json_round_trip():
    tl = Timeline(play(HPI, "q.ge"), delay(Sweep(0, 1, 11, "w")), branch(RO, play(PI)), repeat(2, play(PI)),
                  parallel(play(PI), measure(RO.with_(freq=Sweep(740, 760, 11, "w")))), vz("q.ge", 90),
                  measure(RO, "m"), raw(_fn), frames={"q.ge": 0.5}, name="demo")
    back = Timeline.from_json(tl.to_json())
    assert back == tl and back.name == "demo"
    assert back.ops[-1].fn is _fn


def test_frame_starts_at_its_first_pulse():
    """Waits before the first pulse of a frame do not count (the state starts in g: only relative phases matter)."""
    tl = Timeline(delay(5.0), play(HPI, "f"), delay(0.5), play(HPI, "f"), frames={"f": 1.0})
    a, b = [s.pulse.phase for s in lower(tl).steps if isinstance(s, LPlay)]
    assert float(a) == 0.0 and float(b) == pytest.approx(180.0)


def test_measure_takes_the_core_readout_only():
    with pytest.raises(TypeError, match="Readout"):
        measure({"freq": 750.0})
    with pytest.raises(TypeError, match="Readout"):
        branch(object(), play(PI))


# ---- frame coupling and hardware repeats (phase 3, storage) ------------------------------------------------------------
FT = Envelope("preload_flattop", sigma=0.002)
FA = Pulse("flux_low", 868.35, 0.12, 0.06, FT, name="A")
FB = Pulse("flux_low", 1044.5, 0.13, 0.06, FT, name="B")


def _phases(tl):
    out = []
    for s in lower(tl).steps:
        out += [(i.pulse.name, i.pulse.phase) for i in getattr(s, "items", (s,)) if isinstance(i, LPlay)]
    return out


def test_a_pulse_in_one_frame_shifts_the_coupled_frames():
    """A play in frame B adds 1.5 deg to frame A and -0.25 deg to itself; plays of A shift nothing. Worked by hand."""
    tl = Timeline(play(FA, "A"), play(FB, "B"), play(FB, "B"), play(FA, "A"), play(FA.with_(phase=90.0), "A"),
                  couplings={"B": {"A": 1.5, "B": -0.25}})
    assert tl.frames == {"A": 0.0, "B": 0.0}                    # declared by the coupling
    got = [(n, float(p)) for n, p in _phases(tl)]
    assert got == [("A", 0.0), ("B", 0.0), ("B", -0.25), ("A", 3.0), ("A", 93.0)]
    final = lower(tl).frames
    assert float(final["A"]) == 3.0 and float(final["B"]) == -0.5


def test_coupling_with_detuning_and_parallel_and_sweep():
    """Delays still advance a frame at its detuning; pulses in parallel take the phases from before the step; a
    swept coupling is affine on its axis (the Stark amplification scan)."""
    tl = Timeline(play(FA, "A"), delay(1.0), parallel(play(FB, "B"), play(FB.with_(name="B2"), "B")), play(FA, "A"),
                  frames={"A": 0.1}, couplings={"B": {"A": 2.0}})
    got = [(n, float(p)) for n, p in _phases(tl)]
    assert got == [("A", 0.0), ("B", 0.0), ("B2", 0.0), ("A", 36.0 + 4.0)]
    sw = Timeline(play(FB, "B"), play(FB, "B"), play(FA, "A"), couplings={"B": {"A": Sweep(-3, 3, 7, "adv")}})
    low = lower(sw)
    a = [s.pulse for s in low.steps][-1]
    assert low.axes == {"adv": 7}
    assert [a.phase.at({"adv": k}, low.axes) for k in (0, 3, 6)] == [-6.0, 0.0, 6.0]


def test_couplings_in_json_and_in_nested_timelines():
    inner = Timeline(play(FB, "B"), couplings={"B": {"A": 1.0}})
    tl = Timeline(inner, play(FA, "A"), repeat(3, play(FB, "B"), hw=True), couplings={"A": {"B": Sweep(0, 1, 2, "x")}})
    assert tl.couplings == {"B": {"A": 1.0}, "A": {"B": Sweep(0, 1, 2, "x")}}
    back = Timeline.from_json(tl.to_json())
    assert back == tl and back.ops[-1].hw
    with pytest.raises(ValueError, match="two values"):
        Timeline(inner, Timeline(couplings={"B": {"A": 2.0}}))


def test_a_conditional_pulse_may_not_shift_coupled_frames():
    with pytest.raises(ValueError, match="measurement result"):
        lower(Timeline(branch(RO, play(FB, "B")), couplings={"B": {"A": 1.0}}))


def test_hardware_repeat_is_the_unrolled_train_with_affine_phases():
    """A two-row Floquet train with coupling and a detuned frame: the hardware loop's pulse k has the phase of the
    unrolled train's pulse k (each pass advances by the same amount), and the frames after the loop agree."""
    body = [play(FA, "A"), delay(0.0225), play(FB, "B"), delay(0.0225)]
    kw = dict(frames={"A": 0.05, "B": 0.0}, couplings={"A": {"B": -1.2}, "B": {"A": 2.2}})
    head = [play(FA, "A")]                                    # frame A starts before the loop
    un = lower(Timeline(*head, repeat(6, *body), play(FA, "A"), **kw))
    hw = lower(Timeline(*head, repeat(6, *body, hw=True), play(FA, "A"), **kw))
    loop = [s for s in hw.steps if type(s).__name__ == "LRepeat"][0]
    assert hw.inner == {loop.axis: 6} and hw.axes == {}
    unrolled = [s.pulse.phase.c for s in un.steps if isinstance(s, LPlay)]
    looped = [unrolled[0]] + [s.pulse.phase.at({loop.axis: k}, hw.all_axes)
                              for k in range(6) for s in loop.steps if isinstance(s, LPlay)] + \
             [[s for s in hw.steps if isinstance(s, LPlay)][-1].pulse.phase.c]
    assert looped == pytest.approx(unrolled, abs=1e-9)
    assert {f: float(v) for f, v in hw.frames.items()} == pytest.approx({f: float(v) for f, v in un.frames.items()})


def test_hardware_repeat_refusals():
    with pytest.raises(TypeError, match="no readout"):
        repeat(3, play(FA), measure(RO), hw=True)
    with pytest.raises(ValueError, match="depends on a sweep"):          # the advance per pass is swept
        lower(Timeline(play(FA, "A"), repeat(3, play(FB, "B"), play(FA, "A"), hw=True),
                       couplings={"B": {"A": Sweep(0, 1, 2)}}))
    # ... allowed when the body does not play in that frame (the Stark amplification's B pairs): A after the loop
    low = lower(Timeline(repeat(3, play(FB, "B"), hw=True), play(FA, "A"), couplings={"B": {"A": Sweep(0, 1, 2, "x")}}))
    assert [s for s in low.steps if isinstance(s, LPlay)][0].pulse.phase.at({"x": 1}, low.all_axes) == 3.0
    with pytest.raises(ValueError, match="same phase in every pass"):    # frame A starts inside the body
        lower(Timeline(repeat(3, delay(1.0), play(FA, "A"), hw=True), frames={"A": 0.1}))
    one = lower(Timeline(repeat(1, play(FA), hw=True)))                  # one pass: no loop
    assert one.inner == {} and len(one.steps) == 1
