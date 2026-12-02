"""Converted experiments: they compile on the real V2 assembler (Strumento's mock), keep every
read as shots, and recover the toy model's truth through their own analysis."""

import h5py
import numpy as np
import pytest
from strumento.core.program import StrumentoProgram
from strumento.core.pulses import Seq

from multimode.experiment import lanes_of
from multimode.experiments.floquet_train import FloquetTrain
from multimode.experiments.hold_populations import HoldPopulations
from multimode.experiments.multiparity_confusion import MultiParityConfusion
from multimode.experiments.sideband_rabi import SidebandLengthRabi
from multimode.experiments.swap_error_amp import SwapErrorAmp
from multimode.gates import SIDEBAND


def test_full_reset_compiles_with_one_read_per_lane(dev, soc):
    seq = dev.reset.full(man=True, storage=[4], herald=True) + dev.ladder.f_state(2) + dev.readout.measure()
    prog = StrumentoProgram(dev, seq=seq, reps=5, soc=soc)
    (ro,) = prog.ro_chs.values()
    assert lanes_of(seq) == ["reset_ge", "reset_ef", "herald", "data"]
    assert ro["trigs"] == 4


def test_typos_in_params_fail_at_construction(dev):
    with pytest.raises(ValueError, match="stopp_us"):
        SidebandLengthRabi(dev, stopp_us=1.0)


def test_time_grid_snaps_to_whole_cycles(dev):
    lo, hi = dev.ladder.time_grid(SIDEBAND, 0.01, 1.2, 61)
    step_cycles = (hi - lo) / 60 * 399.36
    assert step_cycles == pytest.approx(round(step_cycles))


def test_sideband_length_rabi(dev, soc):
    out = SidebandLengthRabi(dev, photon=2, stop_us=1.2, points=61, reps=300).run(soc)
    truth = dev.calib.ladder.fg[2].pi.length_us
    assert out.fit.derived["pi_length_us"] == pytest.approx(truth, rel=0.02)
    (u,) = out.updates
    assert u.path == "calib.ladder.fg.2.pi.length_us"
    with h5py.File(out.path) as f:
        assert set(f["lanes"]) == {"reset_ge", "reset_ef", "data"}
        assert "SidebandLengthRabi" in f.attrs["experiment"]


@pytest.mark.parametrize("hardware_repeat", [True, False])
def test_swap_error_amp_gain(dev, soc, hardware_repeat):
    out = SwapErrorAmp(dev, swap="M1-S4", reps=400, reset={"herald": True},
                       hardware_repeat=hardware_repeat).run(soc, save=False)
    (u,) = out.updates
    assert u.value == pytest.approx(1.03 * dev.calib.swaps["M1-S4"].gain, abs=15)


def test_hold_populations_uniform_grid_is_one_program_per_prep(dev, soc):
    out = HoldPopulations(dev, holds_us=list(np.linspace(0, 20, 11)), reps=600).run(soc, save=False)
    assert len(out.result.meta["programs"]) == 6
    assert out.fit.derived["tau_f_us[f_state(1)]"] == pytest.approx(6.0, rel=0.15)


def test_hold_populations_any_list_is_a_host_axis(dev, soc):
    out = HoldPopulations(dev, preps=["f_state(2)"], holds_us=[0, 1, 3, 7], reps=600).run(soc, save=False)
    assert len(out.result.meta["programs"]) == 4 * 4
    assert out.fit.derived["tau_f_us[f_state(2)]"] == pytest.approx(2.4, rel=0.25)


def test_multiparity_confusion(dev, soc):
    out = MultiParityConfusion(dev, reps=1500).run(soc, save=False)
    c = np.array(out.fit.derived["confusion"])
    assert out.fit.success and c.shape == (4, 4)
    assert np.all(c[np.arange(4), out.fit.derived["assignment"]] > 0.8)
    assert set(out.result.meta["lanes"]) >= {"herald", "parity1", "data"}


def test_floquet_train_hardware_loop_is_constant_size(dev, soc):
    sizes = {}
    for n in (2, 800):
        out = FloquetTrain(dev, cycles=[n], reps=20).run(soc, save=False)
        sizes[n] = len(out.result.meta["programs"][0].binprog["pmem"])
    assert sizes[2] == sizes[800]


def test_floquet_train_unrolled_runs_out_of_wave_memory(dev, soc):
    with pytest.raises(RuntimeError):
        FloquetTrain(dev, cycles=[800], hardware_loop=False, reps=20).run(soc, save=False)


def test_prep_is_any_seq(dev, soc):
    prep = Seq().play(dev.qubit.pi("ge")).play(dev.swap("M1-S1", "hpi", phase=90))
    out = SwapErrorAmp(dev, prep=prep, pairs=[1], points=7, reps=20).run(soc, save=False)
    assert out.result.meta["lanes"]["data"].shape == (20, 1, 7, 2)
