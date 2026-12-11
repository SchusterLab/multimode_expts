"""Ports: T1, Ramsey, Ramsey echo, error amplification. Compile on the pinned config with the expt keys of
experiments/autocal (_qubit T1GE/GERAMSEY/EFRAMSEY, _ladder RAMSEY/ERRAMP, _storage EA_STOR) and
configs/experiment_config.yml (RamseyEchoExperiment), acquire on MockQickSocV2, check swept values and data shapes."""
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


def test_wait_step_below_a_cycle_fails(cfg):
    from mmlab.experiments.single_qubit.t1 import T1Experiment
    x = make(T1Experiment, cfg, qubit_only=True, start=0, step=0.001, expts=5, qubit=0, qubit_ef=False, normalize=False)
    with pytest.raises(ValueError, match="half a tProc cycle"):
        x.acquire()


# ---- T1 (autocal _qubit.T1GE / T1EF) ---------------------------------------------------------------------------
@pytest.mark.parametrize("qubit_ef", [False, True])
def test_t1(cfg, qubit_ef):
    from mmlab.experiments.single_qubit.t1 import T1Experiment
    n = 12
    x = make(T1Experiment, cfg, qubit_only=True, start=0.3, step=0.0123, expts=n, qubit=0, qubit_ef=qubit_ef,
             normalize=False, relax_delay=2500)
    d = x.acquire()
    assert d["avgi"].shape == (n,) and d["I"].shape == (REPS * n,)
    assert np.allclose(d["xpts"], 0.3 + 0.0123 * np.arange(n))                    # nominal, as v1
    w = x.prog.get_time_param("wait", "t", as_array=True)
    assert np.allclose(w, np.round(0.3 * F2) / F2 + snap(0.0123) * np.arange(n))
    names = [m.name for m in x.prog.macro_list if type(m).__name__ == "Pulse"]
    assert names == (["pi_qubit_ge", "pi_qubit_ef", "pi_qubit_ge"] if qubit_ef else ["pi_qubit_ge"]) + ["readout"]


# ---- Ramsey (autocal _qubit.GERAMSEY / EFRAMSEY, _ladder.RAMSEY) -------------------------------------------------
RAMSEY = dict(ramsey_freq=0.2, start=0.01, step=0.2, expts=25, user_defined_freq=[False, 3568.2038290468167, 5304, 0.035],
              f0g1_cavity=0, normalize=False, active_reset=False, man_reset=True, storage_reset=False,
              prepulse=(False,), postpulse=(False,), pre_sweep_pulse=None, post_sweep_pulse=None,   # notebook preproc tuples
              pre_active_reset_pulse=False, gate_based=False, advance_phase=0, echoes=[False, 0], relax_delay=200,
              checkEF=False, qubit_ge_init=False, qubit_ge_after=False)


def ramsey(cfg, **kw):
    from mmlab.experiments.single_qubit.t2_ramsey import RamseyExperiment
    x = make(RamseyExperiment, cfg, **dict(RAMSEY, **kw))
    return x, x.acquire()


@pytest.mark.parametrize("v1_clock", [True, False])
def test_ramsey_wait_and_phase(cfg, v1_clock):
    x, d = ramsey(cfg, ramsey_v1_wait_clock=v1_clock)
    n, e = 25, x.cfg.expt
    assert d["avgi"].shape == (n,) and d["idata"].shape == (REPS * n,)
    assert np.allclose(d["xpts"], 0.01 + 0.2 * np.arange(n))
    w = x.prog.get_time_param("wait", "t", as_array=True)
    if v1_clock:   # v1: us2cycles on the 399.36 MHz qubit generator clock, counted by the 430.08 MHz tProc
        t0, dt = np.round(0.01 * 399.36) / V1_TPROC_MHZ, np.round(0.2 * 399.36) / V1_TPROC_MHZ
        assert np.allclose(w, np.round(t0 * F2) / F2 + snap(dt) * np.arange(n))
        assert abs(snap(dt) - dt) <= 0.5 / F2
    else:
        assert np.allclose(w, np.round(0.01 * F2) / F2 + snap(0.2) * np.arange(n))
    ph = x.prog.get_pulse_param("pi2_test_ram_2", "phase", as_array=True)
    assert np.allclose(ph, 360 * e.ramsey_freq * e.step * np.arange(n), atol=1e-3)
    assert x.prog.get_pulse_param("pi2_test_ram", "phase") == 0
    q = x.cfg.device.qubit
    assert x.prog.get_pulse_param("pi2_test_ram", "freq") == pytest.approx(q.f_ge[0], abs=1e-3)
    assert x.prog.get_pulse_param("pi2_test_ram", "gain") == pytest.approx(q.pulses.hpi_ge.gain[0] / 32766, abs=1e-4)


def test_ramsey_ef_large_phase_step(cfg):
    x, d = ramsey(cfg, checkEF=True, qubit_ge_init=True, qubit_ge_after=True, ramsey_freq=3, step=0.5, expts=11)
    q = x.cfg.device.qubit
    assert x.prog.get_pulse_param("pi2_test_ram", "freq") == pytest.approx(q.f_ef[0], abs=1e-3)
    assert x.prog.get_pulse_param("pi2_test_ram", "gain") == pytest.approx(q.pulses.hpi_ef.gain[0] / 32766, abs=1e-4)
    ph = x.prog.get_pulse_param("pi2_test_ram_2", "phase", as_array=True)
    assert np.allclose(ph, 540 * np.arange(11), atol=1e-3)                        # 540 deg per step, wraps in hardware
    names = [m.name for m in x.prog.macro_list if type(m).__name__ == "Pulse" and m.ch == 2]
    assert names[-4:] == ["pi_qubit_ge", "pi2_test_ram", "pi2_test_ram_2", "pi_qubit_ge"]


def test_ramsey_active_reset_and_echoes(cfg):
    x, d = ramsey(cfg, active_reset=True, echoes=[True, 2], user_defined_freq=[True, 3568.2, 5304, 0.035])
    n = 25
    assert x.prog.get_raw()[0].shape == (REPS, n, 3, 2)                          # ge reset, ef reset, final
    assert d["avgi"].shape == (n,) and d["idata"].shape == (REPS * n * 3,)
    assert x.prog.get_pulse_param("pi2_test_ram", "freq") == pytest.approx(3568.2, abs=1e-3)
    w = x.prog.get_time_param("wait", "t", as_array=True)
    for tag in ("wait_echo0", "wait_echo1"):
        assert np.allclose(x.prog.get_time_param(tag, "t", as_array=True), w)
    names = [m.name for m in x.prog.macro_list if type(m).__name__ == "Pulse" and m.name.startswith("pi2_test")]
    assert names == ["pi2_test_ram"] * 5 + ["pi2_test_ram_2"]


def test_ramsey_shot_order_is_v1(cfg):
    from mmlab.experiments.single_qubit._sweeps import v1_shot_order
    x = np.arange(2 * 3 * 4).reshape(2, 3, 4)        # (reps, expts, reads)
    assert np.array_equal(v1_shot_order(x).reshape(3, 2, 4), x.transpose(1, 0, 2))


# ---- Ramsey echo (configs/experiment_config.yml RamseyEchoExperiment) --------------------------------------------
@pytest.mark.parametrize("cpmg,num_pi", [(True, 1), (False, 3)])
def test_echo(cfg, cpmg, num_pi):
    from mmlab.experiments.single_qubit.t2_echo import RamseyEchoExperiment
    n = 11
    x = make(RamseyEchoExperiment, cfg, qubit_only=True, start=0, step=2, expts=n, ramsey_freq=0.02, num_pi=num_pi,
             cpmg=cpmg, cp=not cpmg, qubit=0)
    d = x.acquire()
    assert d["avgi"].shape == (n,) and np.allclose(d["xpts"], 2 * np.arange(n))
    half = snap(2 / 2 / num_pi) * np.arange(n)
    l_pi = x.prog.get_pulse_param("pi_qubit", "total_length")
    for i in range(2 * num_pi):        # w before and after each pi; delay_auto counts from the pi's start, so + its length
        t = x.prog.get_time_param(f"wait_{i}", "t", as_array=True)
        assert np.allclose(t, half + (l_pi if i % 2 else 0))
    p = x.cfg.device.qubit.pulses.pi_ge
    assert x.prog.get_pulse_param("pi_qubit", "phase") == (90 if cpmg else 0)
    assert x.prog.get_pulse_param("pi2_qubit", "gain") == pytest.approx(p.gain[0] / 32766, abs=1e-4)
    assert x.prog.get_pulse_param("pi2_qubit", "total_length") == pytest.approx(2 * p.sigma[0], abs=0.003)   # 4 x sigma/2
    ph = x.prog.get_pulse_param("pi2_qubit_2", "phase", as_array=True)
    assert np.allclose(ph, 360 * 0.02 * 2 * np.arange(n), atol=1e-3)
    names = [m.name for m in x.prog.macro_list if type(m).__name__ == "Pulse"]
    assert names == ["pi2_qubit"] + ["pi_qubit"] * num_pi + ["pi2_qubit_2", "readout"]


# ---- error amplification (autocal _ladder.ERRAMP, _storage.EA_STOR) ----------------------------------------------
ERRAMP = dict(n_pulses=3, active_reset=False, man_reset=True, storage_reset=True, relax_delay=2500,
              start=0, expts=10, step=100, parameter_to_test="gain", pulse_type=["qubit", "ge", "pi", 0])


def _tested(prog):
    return [m.name for m in prog.macro_list if type(m).__name__ == "Pulse" and m.name.startswith("test_")]


def erramp(cfg, **kw):
    from mmlab.experiments.single_qubit.error_amplification import ErrorAmplificationExperiment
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
