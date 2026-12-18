"""Ports: error amplification (and the wait-sweep helper of the coherence ports). Compile on the pinned config with
the expt keys of experiments/autocal (_storage EA_STOR; the old ladder's ERRAMP), acquire on MockQickSocV2, check swept
values and data shapes. The T1 and Ramsey ports were deleted by stream G (12-18; their schedules are frozen in
tests/data/m1_port_frozen.json, tests/labdev/test_sequencer_equivalence.py)."""
from __future__ import annotations

import numpy as np
import pytest

from mmlab import config
from mmlab.hw import V1_TPROC_MHZ
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt

F2 = 1 / SOCCFG.cycles2us(1)          # v2 tProc, 399.36 MHz
REPS = 10


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def make(cls, cfg, qubit_only=False, **expt):
    x = cls.__new__(cls)
    x.cfg = with_expt(cfg, **expt)
    x.cfg.expt.reps = REPS
    if qubit_only:                     # T1 / echo configs give `qubit`, not `qubits`
        del x.cfg.expt["qubits"]
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG)}
    return x


def snap(step_us):
    return np.round(step_us * F2) / F2


def test_wait_step_below_a_cycle_fails():
    from types import SimpleNamespace

    from mmlab.experiments.single_qubit._sweeps import wait_sweep
    prog = SimpleNamespace(cycles2us=SOCCFG.cycles2us)
    with pytest.raises(ValueError, match="half a tProc cycle"):
        wait_sweep(prog, "wait", 0.0, 0.001, 5)
    sw = wait_sweep(prog, "wait", 0.0, 0.2, 5)            # 0.2 us snaps to 80 cycles of the 399.36 MHz tProc
    assert sw.spans["wait"] == pytest.approx(4 * snap(0.2), abs=1e-9)


# ---- error amplification (autocal _ladder.ERRAMP, _storage.EA_STOR) ----------------------------------------------
ERRAMP = dict(n_pulses=3, active_reset=False, man_reset=True, storage_reset=True, relax_delay=2500,
              start=0, expts=10, step=100, parameter_to_test="gain", pulse_type=["qubit", "ge", "pi", 0])


def _tested(prog):
    return [m.name for m in prog.macro_list if type(m).__name__ == "Pulse" and m.name.startswith("test_")]


def erramp(cfg, **kw):
    from mmlab.experiments.single_qubit.error_amplification import (
        ErrorAmplificationExperiment,
    )
    x = make(ErrorAmplificationExperiment, cfg, **dict(ERRAMP, **kw))
    return x, x.acquire()


def test_erramp_qubit_gain(cfg):
    x, d = erramp(cfg, start=8000.7, step=150.0)
    assert d["avgi"].shape == (3, 10) and np.array_equal(d["N_pts"], [1, 2, 3])
    assert np.allclose(d["x_pts"], 8000.7 + 150 * np.arange(10))                  # nominal, as v1
    g = x.prog.get_pulse_param("test_0", "gain", as_array=True)
    assert np.allclose(g, (8000 + 150 * np.arange(10)) / 32766, atol=2e-5)         # v1: int(start) + int(step) * k
    assert x.prog.get_pulse_param("test_0", "freq") == pytest.approx(x.cfg.device.qubit.f_ge[0], abs=1e-3)
    assert _tested(x.prog) == ["test_0"] * 6                              # last row: 2 * n_pulses * pi_frac
    gap = [m for m in x.prog.macro_list if type(m).__name__ == "Delay" and m.t == pytest.approx(10 / V1_TPROC_MHZ)]
    assert len(gap) == 6


def test_erramp_qubit_hpi_frequency_phases(cfg):
    x, d = erramp(cfg, parameter_to_test="frequency", pulse_type=["qubit", "ge", "hpi", 30], start=3568.0, step=0.01,
                  n_pulses=2, scramble_sync_cycles=0)
    f = x.prog.get_pulse_param("test_0", "freq", as_array=True)
    assert np.allclose(f, 3568.0 + 0.01 * np.arange(10), atol=1e-4)
    phases = {n: x.prog.get_pulse_param(n, "phase") for n in x.prog.test_names.values()}
    played = [phases[n] for n in _tested(x.prog)]
    # v1: first group at the register phase 0, then p + 180, p, p + 180; pi_frac 2 pulses per group
    assert np.allclose(played, [0, 0, 210, 210, 30, 30, 210, 210], atol=1e-3)
    assert not [m for m in x.prog.macro_list if type(m).__name__ == "Delay" and m.t == pytest.approx(10 / V1_TPROC_MHZ)]


@pytest.mark.parametrize("active_reset", [False, True])
def test_erramp_storage_flat_top(cfg, active_reset):
    x, d = erramp(cfg, pulse_type=["storage", "M1-S1", "pi", 0], start=4000, step=40, expts=6, n_start=0, n_step=1,
                  n_pulses=2, active_reset=active_reset, storage_reset=False)
    assert d["avgi"].shape == (3, 6)
    assert x.prog.get_raw()[0].shape == (REPS, 6, 3 if active_reset else 1, 2)
    ds = x.cfg.device.storage._ds_storage
    assert x.prog.get_pulse_param("test_0", "freq") == pytest.approx(ds.get_freq("M1-S1"), abs=1e-3)
    assert x.prog.get_pulse_param("test_0", "length") == pytest.approx(ds.get_pi("M1-S1"), abs=0.003)
    g = x.prog.get_pulse_param("test_0", "gain", as_array=True)
    assert np.allclose(g, (4000 + 40 * np.arange(6)) / 32766, atol=2e-5)
    assert len(_tested(x.prog)) == 4


def test_erramp_multiphoton_frequency(cfg):
    x, d = erramp(cfg, parameter_to_test="frequency", pulse_type=["multiphoton", "g1-e1", "pi", 0], start=3560.0,
                  step=0.05, expts=8, n_pulses=1)
    f = x.prog.get_pulse_param("test_0", "freq", as_array=True)
    assert np.allclose(f, 3560.0 + 0.05 * np.arange(8), atol=1e-4)
    assert d["avgi"].shape == (1, 8)
