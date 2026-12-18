"""The Floquet nodes of mmlab/calib without a board: declared reads, the graph, the seed and the locate estimator on
synthetic data with known truth. The physics runs (sim board) are in tests/labdev/test_calib_floquet_sim.py."""
from __future__ import annotations

import pytest

from mmlab.calib import floquet as F
from mmlab.core import node as N
from tests.test_calib_nodes import bf5_device


FLQ = F.floquet_nodes((4, 6), passes=("coarse",))


@pytest.mark.parametrize("nd", FLQ, ids=[n.name for n in FLQ])
def test_each_floquet_node_reads_exactly_what_it_declares(nd):
    au = N.audit(nd, bf5_device())
    assert au.ok, f"{nd.name}: declared but not read {au.unused}; pulse keys not declared {au.undeclared}"


# ---- the locate estimator -------------------------------------------------------------------------------------------
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from mmlab.core.run import Data  # noqa: E402

LOC = Path(__file__).parent / "data" / "floquet_locate"
IG, IE = -7.45, 1.47


def _data(freq, length, m):
    return Data(x={"length": np.asarray(length, float), "freq": np.asarray(freq, float)}, units={}, z={"m": m},
                shots={}, reads=["m"], report={})


def synthetic(f0, rabi, contrast, start=0.78, noise=0.03, pi_frac=40, seed=4):
    """A Floquet chevron in P(e) (21 rows +- 0.4 MHz x 60 plateaus), the swap from `start` down by `contrast` x the
    generalised Rabi form on the drive time pi_frac x plateau; m on the readout axis (Ig, Ie)."""
    rng = np.random.default_rng(seed)
    freq = f0 + 0.013 + np.linspace(-0.4, 0.4, 21)
    length = np.linspace(0.02, 0.41, 60)
    t = pi_frac * length
    pe = np.empty((length.size, freq.size))
    for j, f in enumerate(freq):
        w = np.sqrt(rabi ** 2 + (f - f0) ** 2)
        pe[:, j] = start - 2 * contrast * (rabi / w) ** 2 * np.sin(np.pi * w * t) ** 2 + rng.normal(0, noise, t.size)
    return _data(freq, length, IG + pe * (IE - IG) + 0j)


@pytest.mark.parametrize("code, reps", [("c5ktr_2", 300), ("crv6g_2", 100)])
def test_locate_passes_the_low_contrast_floquet_chevron_of_bf5(code, reps):
    """bf5 0.40 mA M1-S4 12-18: a clean Floquet chevron with contrast 0.23-0.25 (300 and 100 reps). The old test
    (darkest P(e) <= 0.35) stopped both as READOUT; now they pass with f0 near 878.845 MHz and the rate at the target
    1 / (2 x 40 x 0.066 us) = 0.189 (the seeded gain was right)."""
    z = np.load(LOC / f"{code}.npz")
    ig, ie = z["levels"]
    r = F.fit_locate_node(float(ig), float(ie), 40, **F.LOCATE_LEVELS)(_data(z["freq"], z["length"], z["m"]))
    assert r["ok"], r["reason"]
    assert r["f0"] == pytest.approx(878.845, abs=0.01)
    assert r["rabi"] == pytest.approx(0.189, rel=0.03)
    assert 0.15 < r["contrast_at_f0"] < 0.3 and r["pe_min"] > 0.35


def test_locate_known_truth_low_contrast_and_noise():
    """Synthetic chevrons with known truth: contrast 0.25 (as bf5) gives f0 and the rate; contrast 0.05 is NOISE
    (more reps); a low start level (no photon in M1) is READOUT."""
    f0, rabi = 878.85, 0.19
    r = F.fit_locate_node(IG, IE, 40, **F.LOCATE_LEVELS)(synthetic(f0, rabi, 0.25))
    assert r["ok"], r["reason"]
    assert r["f0"] == pytest.approx(f0, abs=0.005) and r["rabi"] == pytest.approx(rabi, rel=0.03)
    weak = F.fit_locate_node(IG, IE, 40, **F.LOCATE_LEVELS)(synthetic(f0, rabi, 0.05, noise=0.01))
    assert not weak["ok"] and N.Verdict.of(weak).reason == N.Reason.NOISE, weak["reason"]
    low = F.fit_locate_node(IG, IE, 40, **F.LOCATE_LEVELS)(synthetic(f0, rabi, 0.25, start=0.4))
    assert not low["ok"] and N.Verdict.of(low).reason == N.Reason.READOUT
