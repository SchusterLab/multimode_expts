import numpy as np
import pytest

from mmlab.core.pulse import CONST, Envelope, Pulse, Sweep


def test_sweep_values_and_step():
    s = Sweep(0.0, 10.0, 101, name="wait")
    assert s.step == pytest.approx(0.1)
    assert np.allclose(s.values()[[0, -1]], [0.0, 10.0])


def test_sweep_needs_two_points():
    with pytest.raises(ValueError):
        Sweep(0, 1, 1)


@pytest.mark.parametrize("kw", [dict(kind="gauss"), dict(kind="flat_top"), dict(kind="arb")])
def test_envelope_needs_its_parameter(kw):
    with pytest.raises(ValueError):
        Envelope(**kw)


def test_pulse_override_and_sweeps():
    p = Pulse("qubit", freq=3562.6, gain=0.2, length=0.08, envelope=Envelope("gauss", sigma=0.02),
              reads=("q:qubit.f_ge",))
    q = p.with_(gain=Sweep(0, 0.5, 51, name="amp"))
    assert p.gain == 0.2 and isinstance(q.gain, Sweep)
    assert set(q.sweeps()) == {"gain"} and p.sweeps() == {}
    assert q.reads == p.reads and q.envelope.sigma == 0.02
    assert Pulse("readout", 7000.0, 0.1, 2.0).envelope == CONST
