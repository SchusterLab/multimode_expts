"""The simulator plays a swept pulse length at the values the compiler plays and reports (the generator-snapped steps,
timeline.snap_pulse_steps), on every line whose generator clock differs from the tProc's. Before 12-18 the simulator
played the requested steps: a length Rabi then fitted a Rabi frequency off by requested / snapped step (5 % on the
f0-g1 sideband) while the data's x were the snapped values."""
from __future__ import annotations

import numpy as np
import pytest

from mmlab.core.compile import compile as _compile
from mmlab.core.compile import gen_of
from mmlab.core.mock import MockQickSocV2
from mmlab.core.pulse import Envelope, Pulse, Sweep
from mmlab.core.readout import Readout
from mmlab.core.sim import Model, Responder
from mmlab.core.timeline import LPlay, Timeline, measure, play

from .test_sequencer_sim import SOCCFG, WIRING


def _played(resp, axis):
    plays = [s for s in resp.low.steps if isinstance(s, LPlay) and s.pulse.length.spans]
    assert plays
    n = resp.low.all_axes[axis]
    return np.array([plays[0].pulse.length.at({axis: k}, resp.low.all_axes) for k in range(n)])


@pytest.mark.parametrize("line, step", [("sideband", 0.0079), ("sideband", 0.0263), ("qubit", 0.0079),
                                        ("flux_low", 0.0158)])
def test_sim_and_compiler_play_the_same_swept_lengths(line, step):
    if line not in (WIRING.get("dacs") or {}):
        pytest.skip(f"no {line} line in the test wiring")
    n = 41
    L = Sweep(0.0075, 0.0075 + step * (n - 1), n, "length")
    env = Envelope("flat_top", sigma=0.005) if line != "qubit" else Envelope("const")
    p = Pulse(line=line, freq=100.0 if line != "qubit" else 3563.0, gain=0.2, length=L, envelope=env, name="p")
    ro = Readout(freq=750.0, gain=0.02, length=2.0, trig_offset=0.5)
    tl = Timeline(play(p), measure(ro))
    _, report = _compile(tl, SOCCFG, WIRING, reps=1)
    reported = np.asarray(next(s["values"] for s in report["swept"] if s["par"] == "length"), float)
    resp = Responder(Model())
    MockQickSocV2(SOCCFG, respond=resp).load_timeline(tl, WIRING)
    played = _played(resp, "length")
    assert played == pytest.approx(reported, abs=1e-9)
    f = float(SOCCFG["gens"][gen_of(WIRING, line)[0]]["f_fabric"])
    k = np.diff(played) * f
    assert np.allclose(k, np.round(k)), "steps are whole generator cycles"
    # without the wiring (an old caller) the simulator still plays the requested steps
    resp2 = Responder(Model())
    resp2.load(tl)
    assert _played(resp2, "length")[-1] == pytest.approx(L.stop)
