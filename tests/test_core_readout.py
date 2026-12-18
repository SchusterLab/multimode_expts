"""mmlab.core.readout: the shot layout by read name and the discriminator. Pure (repo env)."""
import numpy as np
import pytest

from mmlab.core.readout import Discriminator, Readout, ShotLayout, herald_mask


def test_layout_by_name():
    lay = ShotLayout(("reset_ge", "herald", "m"), (("wait", 3),))
    avg = np.zeros((3, 3, 2))
    avg[2, :, 0] = [1, 2, 3]
    avg[1, :, 1] = 5
    z = lay.averages(avg)
    assert list(z) == ["reset_ge", "herald", "m"]
    assert np.allclose(z["m"], [1, 2, 3]) and np.allclose(z["herald"], 5j)
    assert lay.index("herald") == 1 and lay.shape == (3,)
    with pytest.raises(KeyError, match="no read named"):
        lay.index("nope")
    with pytest.raises(ValueError):
        lay.averages(np.zeros((2, 3, 2)))


def test_shots_and_herald():
    lay = ShotLayout(("herald", "m"), (("state", 2),))
    raw = np.zeros((4, 2, 2, 2))            # reps, state, reads, IQ
    raw[:, :, 0, 0] = [[-1, -1], [5, -1], [-1, 5], [-1, -1]]
    s = lay.shots(raw)
    keep = herald_mask(s, "herald", Discriminator(0.0, 0.0))
    assert keep.tolist() == [[True, True], [False, True], [True, False], [True, True]]


def test_discriminator_rotation():
    d = Discriminator(angle_deg=90.0, threshold=1.0)
    assert d.excited(2j) and not d.excited(0.5j) and not d.excited(2.0)
    assert Discriminator.from_assessment({"angle_deg": 30, "threshold": 2}).threshold == 2.0


def test_readout_window_default():
    r = Readout(freq=750.0, gain=0.02, length=2.0, trig_offset=0.47)
    assert r.window_us == 2.0 and r.with_(window=1.5).window_us == 1.5
