"""Ports: 1-mode Wigner and process tomography, 1-qubit state tomography, dual-rail single shot, the dual-rail
experiments (parity phase, both sandboxes, T1, Ramsey, fidelity checks), mmlab/dual_rail_base and the base's joint
parity / slow-pi readouts. Compile on the pinned config, acquire on MockQickSocV2, check the played pulses
(displacements, parity, joint parity, conditional branches, sweeps) against v1's intent and the data shapes the v1
analysis reads, then run the v1 analysis on the port's data."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.MM_base import MM_base
from mmlab.base import MMProgramV2
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt
from tests.labdev.test_port_qsim import FULL, REPS, cfg, check_table, ground, played, with_prefix  # noqa: F401
from tests.labdev.test_port_qsim_small import steps

DR = dict(manipulate=1, storage_swap=3, storage_parity=1)        # the pinned dataset has joint parity for M1-S1 only


def make(cfg, cls, respond=ground, **expt):
    x = cls.__new__(cls)
    x.cfg = with_expt(cfg, **expt)
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=respond)}
    return x


def names(prog):
    return [n for n, _ in played(prog)]


def n_reads(prog):
    return names(prog).count("readout")


def after(s, first):
    """steps from the first play of `first` on."""
    return s[next(k for k, x in enumerate(s) if x[0] == "P" and x[1] == first):]


def phases(prog, name):
    return np.asarray(prog.get_pulse_param(name, "phase", as_array=True), dtype=float)


def first_read_high(n, reads):
    """Mock data: read 0 of every shot far above threshold, the others far below."""
    out = []
    for r in reads:
        a = np.full((n, r, 2), -10 ** 6, dtype=np.int64)
        a[:, 0, :] = 10 ** 6
        out.append(a.reshape(-1, 2))
    return out


# ---- Wigner tomography -----------------------------------------------------------------------------------------------
def test_wigner_displacement_parity_and_shapes(cfg):
    from experiments.qubit_cavity.single_mode_wigner_tomography import WignerTomography1ModeExperiment as V1
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import WignerTomography1ModeExperiment
    alphas = [[0.5, 0.2], [1.0, -1.0]]
    x = make(cfg, WignerTomography1ModeExperiment, alpha_list=alphas, pulse_correction=True, prepulse=True,
             gate_based=True, pre_sweep_pulse=[["qubit", "ge", "pi", 0]])
    d = x.acquire()
    assert d["alpha"].shape == (2,) and d["avgi"].shape == (4,) and d["i0"].shape == (4, 1, REPS)
    p, man = x.prog, cfg.device.manipulate
    (disp,) = with_prefix(p, "displace")
    a = np.conj(1.0 - 1.0j)
    assert p.pulses[disp].gen_chs == [cfg.hw.soc.dacs.manipulate_in.ch[0]]
    assert p.get_pulse_param(disp, "freq") == pytest.approx(man.f_ge[0], abs=1e-3)
    assert p.get_pulse_param(disp, "gain") == pytest.approx(int(abs(a) / man.gain_to_alpha[0]) / FULL, abs=1e-4)
    assert p.get_pulse_param(disp, "phase") == pytest.approx((np.angle(a) * 180 / np.pi - 90) % 360, abs=1e-3)
    s = after(steps(p), disp)
    assert s[0] == ("P", disp, "auto") and s[1] == ("D", 0) and s[2] == ("P", "hpi_qubit_ge", "auto")
    assert s[3] == ("D", pytest.approx(man.revival_time[0], abs=3e-3)) and s[4][2] == 0
    assert p.get_pulse_param(s[4][1], "phase") == pytest.approx(0, abs=1e-3)     # pulse_correction: second run, 0 deg
    assert s[5][0] == "D" and s[6] == ("P", "readout", 0)                        # measure_wrapper: 10 cycles, readout
    check_table(p, with_prefix(p, "pre_"), p.get_prepulse_creator([["qubit", "ge", "pi", 0]]).pulse)
    x.analyze()
    assert d["parity"].shape == (2,)
    assert WignerTomography1ModeExperiment.analyze is V1.analyze


def test_wigner_first_run_second_pulse_at_180(cfg):
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import WignerTomography1ModeExperiment
    x = make(cfg, WignerTomography1ModeExperiment, alpha_list=[[0.3, 0.0]], prepulse=False)
    x.acquire()
    s = after(steps(x.prog), "hpi_qubit_ge")
    assert x.prog.get_pulse_param(s[2][1], "phase") == pytest.approx(180, abs=1e-3)


@pytest.mark.parametrize("mode,reads", [("reset", 2), ("postselect", 2)])
def test_wigner_sigma_z_lane(cfg, mode, reads):
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import WignerTomography1ModeExperiment
    x = make(cfg, WignerTomography1ModeExperiment, alpha_list=[[0.3, 0.0]], prepulse=False, sigma_z_mode=mode)
    d = x.acquire()
    assert n_reads(x.prog) == reads and d["i0"].shape == (1, 1, REPS * reads)
    conditional = [m for m in x.prog.macro_list if type(m).__name__ == "CondJump"]
    assert len(conditional) == (1 if mode == "reset" else 0)                     # 'reset': conditional ge pi
    x.analyze()
    assert np.isfinite(d["sigma_z_raw"])


def test_wigner_measure_parity_plays_a_parity_herald(cfg):
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import WignerTomography1ModeExperiment
    x = make(cfg, WignerTomography1ModeExperiment, alpha_list=[[0.3, 0.0]], prepulse=False, measure_parity=True)
    x.acquire()
    assert x.cfg.expt.sigma_z_mode == "postselect" and n_reads(x.prog) == 2
    assert len(with_prefix(x.prog, "sigmaz__parity_")) == 2                      # pi/2, [wait], pi/2


def test_wigner_sigma_z_measure_runs_without_displacement(cfg):
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import (
        WignerTomography1ModeExperiment, WignerTomography1ModeProgram)
    c = with_expt(cfg, prepulse=False, sigma_z_mode="measure", amp_placeholder=0, phase_placeholder=0.0,
                  phase_second_pulse=180, parity_fast=False)
    p = WignerTomography1ModeProgram(SOCCFG, c)
    assert with_prefix(p, "displace") == [] and "hpi_qubit_ge" not in names(p) and n_reads(p) == 1
    x = make(cfg, WignerTomography1ModeExperiment, alpha_list=[[0.3, 0.0]], prepulse=False, sigma_z_mode="measure")
    d = x.acquire()
    assert d["sigma_z_raw"] == pytest.approx(1.0) and x.cfg.expt.sigma_z_mode == "off"   # ground data: all g
    assert with_prefix(x.prog, "displace")


def test_wigner_opt_ctrl_paths_stubbed(cfg):
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import WignerTomography1ModeExperiment
    x = make(cfg, WignerTomography1ModeExperiment, alpha_list=[[0.3, 0.0]], prepulse=False,
             opt_pulse=[["opt_cont", "fock", "1"]], IQ_table={})
    with pytest.raises(NotImplementedError, match="load_opt_ctrl_pulse"):
        x.acquire()
    x = make(cfg, WignerTomography1ModeExperiment, alpha_list=[[0.3, 0.0]], prepulse=False, IQ_table={})
    with pytest.raises(ValueError, match="opt_pulse is not"):
        x.acquire()


def test_process_tomography(cfg):
    from experiments.qubit_cavity.single_mode_wigner_tomography import ProcessTomographyExperiment as V1
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import ProcessTomographyExperiment
    states = [[["qubit", "ge", "hpi", 0]], [["qubit", "ge", "pi", 0]]]
    x = make(cfg, ProcessTomographyExperiment, respond=first_read_high, alpha_list=[[0.5, 0.5]],
             cardinal_states=states, gate_based=True, wait_list=[0.0, 0.5], repeat_list=[1, 2], displace_length=0.05,
             parity_fast=False, parity_shot=True, pulse_correction=True)
    d = x.acquire()
    assert d["avgi"].shape == (2, 2, 2, 2) and d["i0"].shape == (2, 2, 2, 2)
    assert d["i0"][1, 1, 1, 1].shape == (1, REPS * 3)                           # parity_shot x 2 + final
    assert np.all(d["avgi"] > 0)                                                 # v1: the first read
    p, man = x.prog, cfg.device.manipulate
    (disp,) = with_prefix(p, "displace")
    gain = int(abs(np.conj(0.5 + 0.5j)) / man.gain_to_alpha[0] * man.displace_sigma[0] / 0.05)
    assert p.get_pulse_param(disp, "gain") == pytest.approx(gain / FULL, abs=1e-4)
    assert ("D", 0.5) in steps(p) and n_reads(p) == 3
    check_table(p, with_prefix(p, "state_"), p.get_prepulse_creator(states[1]).pulse)
    assert ProcessTomographyExperiment.analyze is V1.analyze


# ---- state tomography --------------------------------------------------------------------------------------------
def test_state_tomography(cfg):
    from experiments.single_qubit.state_tomography_1q import StateTomography1QExperiment as V1
    from mmlab.experiments.single_qubit.state_tomography_1q import StateTomography1QExperiment, StateTomography1QProgram
    x = make(cfg, StateTomography1QExperiment, state_prep_seq=[["qubit", "ge", "hpi", 0]], active_reset=True,
             pre_selection_reset=True, state_prep_postselect=True)
    d = x.acquire()
    n = MM_base.lane_layout(x.cfg)["n_active_reset"] + 2
    assert d["read_num"] == n and d["i0_Z"].shape == (REPS, n) and d["i0_Y"].shape == (REPS, n)
    for basis, phase in (("Y", 0), ("X", 90)):
        p = StateTomography1QProgram(SOCCFG, with_expt(cfg, tomo_basis=basis))
        (rot,) = with_prefix(p, "tomo_rot_")
        assert p.get_pulse_param(rot, "phase") == pytest.approx(phase, abs=1e-3)
        assert p.get_pulse_param(rot, "gain") == pytest.approx(p.hpi_ge_gain / FULL, abs=1e-4)
    assert with_prefix(StateTomography1QProgram(SOCCFG, with_expt(cfg, tomo_basis="Z")), "tomo_rot_") == []
    x.analyze()
    assert d["counts"]["Z"] == (REPS, 0)
    assert StateTomography1QExperiment.analyze is V1.analyze
    x = make(cfg, StateTomography1QExperiment, opt_pulse=[["opt_cont", "fock", "1"]], IQ_table={})
    with pytest.raises(NotImplementedError, match="load_opt_ctrl_pulse"):
        x.acquire()


# ---- dual-rail single shot ---------------------------------------------------------------------------------------
def test_dual_rail_single_shot(cfg):
    from mmlab.experiments.single_qubit.dual_rail_single_shot import HistogramPrepulseDualRailExperiment
    table = [[4000.0], [1000], [0.0], [0.0], [2], ["gauss"], [0.02]]
    x = make(cfg, HistogramPrepulseDualRailExperiment, active_reset=True, pre_selection_reset=True, prepulse=False,
             measurement_pulse_list=[table, table])
    d = x.acquire()
    assert d["I"].shape == (REPS * 5,) and n_reads(x.prog) == 5
    s = after(steps(x.prog), with_prefix(x.prog, "1_meas_")[0])
    assert s[1:4] == [("D", 0.01), ("D", 0.05), ("P", "readout", 0)]
    between = after(steps(x.prog), with_prefix(x.prog, "0_meas_")[0])
    assert ("P", "pi_qubit_ge", 0) in between[:12]                              # ge reset between the tables
    x = make(cfg, HistogramPrepulseDualRailExperiment, active_reset=True, prepulse=False,
             measurement_pulse_list=[table])
    with pytest.raises(RuntimeError, match="v1's count is 4"):                  # v1 assumed 3 active-reset lanes
        x.acquire()


# ---- joint parity, slow pi (mmlab/base.py) -------------------------------------------------------------------------
def _sandbox_prog(cfg, **expt):
    from mmlab.experiments.dual_rail.dual_rail_sandbox_v2 import DualRailSandboxV2Program
    e = dict(manipulate=1, storage_swap=[3], storage_parity=[1], state_start=["00"], measure_pairs=[0])
    e.update(expt)
    return DualRailSandboxV2Program(SOCCFG, with_expt(cfg, **e))


@pytest.mark.parametrize("fast", [False, True])
def test_joint_parity_pulse_and_reset(cfg, fast):
    p = _sandbox_prog(cfg, pulse_sequence=[("joint_parity", 0)], parity_fast=fast)
    freq, gain, length, wait = cfg.device.storage._ds_storage.get_joint_parity("M1-S1")
    hpi = "hpi_qubit_ge_fast" if fast else "hpi_qubit_ge"
    s = after(steps(p), hpi)
    (flux,) = with_prefix(p, "jp_flux_")
    assert s[:5] == [("P", hpi, "auto"), ("D", 0), ("D", 0.01), ("P", flux, 0), ("D", 0.01)]
    assert s[5] == ("D", pytest.approx(wait)) and s[6][2] == 0 and s[7] == ("P", "readout", 0)  # readout with the pi/2
    assert p.get_pulse_param(s[6][1], "phase") == pytest.approx(0, abs=1e-3)
    assert p.get_pulse_param(s[6][1], "gain") == pytest.approx(p.get_pulse_param(hpi, "gain"), abs=1e-6)
    assert p.pulses[flux].gen_chs == [cfg.hw.soc.dacs.flux_low.ch[0]]
    assert p.get_pulse_param(flux, "freq") == pytest.approx(freq, abs=1e-3)
    assert p.get_pulse_param(flux, "gain") == pytest.approx(int(gain) / FULL, abs=1e-4)
    assert p.get_pulse_param(flux, "length") == pytest.approx(length, abs=3e-3)
    kinds = [type(m).__name__ for m in p.macro_list]
    i = kinds.index("CondJump")
    assert kinds[i + 1:i + 3] == ["Pulse", "Label"] and p.macro_list[i + 1].name == "pi_qubit_ge"
    assert p.macro_list[i + 3].t == 2.0                                           # JP_RESET_SYNC_TIME
    q = _sandbox_prog(cfg, pulse_sequence=[("joint_parity", 0)], parity_fast=fast, jp_sync_before_readout=True)
    assert after(steps(q), hpi)[7:9] == [("D", 0), ("P", "readout", 0)]


def test_slow_pi_readout(cfg):
    p = _sandbox_prog(cfg, measure_parity=False, state_start=["1"])
    slow = with_prefix(p, "slow_ge_reset")
    v = cfg.device.qubit.pulses.very_slow_pi_ge
    assert len(slow) == 2 and n_reads(p) == 2
    for n in slow:
        assert p.get_pulse_param(n, "length") == pytest.approx(v.length[0], abs=3e-3)
        assert p.get_pulse_param(n, "gain") == pytest.approx(v.gain[0] / FULL, abs=1e-4)
        assert p.get_pulse_param(n, "freq") == pytest.approx(cfg.device.qubit.f_ge[0], abs=1e-3)
    kinds = [type(m).__name__ for m in p.macro_list]
    last_label = len(kinds) - 1 - kinds[::-1].index("Label")
    assert p.macro_list[last_label + 1].t == pytest.approx(cfg.device.readout.relax_delay[0])   # final_sync, last read


# ---- parity phase ------------------------------------------------------------------------------------------------
def test_parity_phase(cfg):
    from experiments.dual_rail.parity_phase import ParityPhaseExperiment as V1
    from mmlab.experiments.dual_rail.parity_phase import ParityPhaseExperiment
    x = make(cfg, ParityPhaseExperiment, **DR, start=10, step=30, expts=13, state_start=["00", "11"],
             active_reset=False)                                                 # v1 reads expt.active_reset
    d = x.acquire()
    assert list(d["xpts"]) == [10 + 30 * k for k in range(13)]
    assert d["avgi_11"].shape == (13,) and d["idata_11"].shape == (13 * REPS,)
    p = x.prog
    assert phases(p, "parity_phase_hpi2") == pytest.approx(10 + 30 * np.arange(13), abs=1e-2)
    seq = p.prep_man_photon(1) + [["storage", "M1-S1", "pi", 0]] + p.prep_man_photon(1) + [["storage", "M1-S3", "pi", 0]]
    check_table(p, with_prefix(p, "state_prep_"), p.get_prepulse_creator(seq).pulse)
    (swap_in,) = with_prefix(p, "swap_in_")
    (flux,) = [n for n in with_prefix(p, "parity_") if n != "parity_phase_hpi2"]
    freq = cfg.device.storage._ds_storage.get_joint_parity("M1-S1")[0]
    assert p.get_pulse_param(flux, "freq") == pytest.approx(freq, abs=1e-3)
    wait = cfg.device.storage._ds_storage.get_joint_parity("M1-S1")[3]
    s = after(steps(p), swap_in)
    assert s[2:9] == [("P", "hpi_qubit_ge", "auto"), ("D", 0), ("D", 0.01), ("P", flux, 0), ("D", 0.01),
                      ("D", pytest.approx(wait)), ("D", 0.01)]
    assert s[9] == ("P", "parity_phase_hpi2", 0)
    x.analyze()
    assert ParityPhaseExperiment.display is V1.display


def test_parity_phase_pre_selection(cfg):
    from mmlab.experiments.dual_rail.parity_phase import ParityPhaseExperiment
    x = make(cfg, ParityPhaseExperiment, **DR, start=0, step=45, expts=8, active_reset=True, pre_selection_reset=True)
    d = x.acquire()
    assert d["avgi_00"].shape == (8,) and np.all(np.isfinite(d["avgi_00"]))


# ---- sandboxes ---------------------------------------------------------------------------------------------------
def test_sandbox_v2_lanes_gates_and_analysis(cfg):
    from mmlab.experiments.dual_rail.dual_rail_sandbox_v2 import DualRailSandboxV2Experiment
    seq = [("wait", 1.0), ("joint_parity", 0), ("X/2", 1), ("Y", 0)]
    x = make(cfg, DualRailSandboxV2Experiment, manipulate=1, storage_swap=[3, 4], storage_parity=[1, 2],
             state_start=["+", "1"], pulse_sequence=seq, measure_pairs=[0, 1], active_reset=True,
             pre_selection_reset=True, state_prep_postselect=True, reset_before_dual_rail=True,
             reset_after_dual_rail=True)
    d = x.acquire()
    n = MM_base.lane_layout(x.cfg)["n_active_reset"] + 1 + 1 + 4 + 2
    assert d["read_num"] == n == n_reads(x.prog) and d["i0"].shape == (1, REPS * n)
    p = x.prog
    assert ("D", 1.0) in steps(p)
    gate = p.dual_rail_gate_sequence("X/2", "M1-S4", "M1-S2", phase_offset=p.compiled_ops[2]["phase_offset"])
    check_table(p, with_prefix(p, "gate2_"), p.get_prepulse_creator(gate).pulse)
    prep = p.prep_dual_rail_logical_state("+", "M1-S3", "M1-S1")
    check_table(p, with_prefix(p, "sprep_p0_"), p.get_prepulse_creator(prep).pulse)
    x.analyze()


def test_sandbox_v1(cfg):
    from mmlab.experiments.dual_rail.dual_rail_sandbox import DualRailSandboxExperiment
    x = make(cfg, DualRailSandboxExperiment, **{**DR, "storage_swap": 3}, state_start=["10", "01"], parity_flag=True,
             repeat_count=2, wait_time=[0, 1.5])
    d = x.acquire()
    assert d["i0_01_r2_w1.5"].shape == (1, REPS * 4) and d["read_num_10_r2_w0"] == 4
    assert steps(x.prog).count(("D", 1.5)) == 2 and len(with_prefix(x.prog, "jp_flux_")) == 2
    x.analyze()


# ---- T1 and Ramsey -----------------------------------------------------------------------------------------------
def _sweep_delays(prog):
    return [m.t for m in prog.macro_list if type(m).__name__ == "Delay" and not isinstance(m.t, (int, float))]


def test_dual_rail_t1(cfg):
    from mmlab.experiments.dual_rail.dual_rail_t1 import DualRailT1Experiment
    x = make(cfg, DualRailT1Experiment, **DR, start=1.0, step=2.0, expts=4, n_checks=2, state_start=["10", "01"])
    d = x.acquire()
    assert d["i0_10"].shape == (4, REPS * 4) and d["read_num_01"] == 4 and "jp_overhead" in d
    p = x.prog
    waits = _sweep_delays(p)
    assert len(waits) == 3 and len(with_prefix(p, "jp_flux_")) == 2
    assert waits[0].start == pytest.approx(1.0 / 3, abs=3e-3)
    assert waits[0].spans["wait"] == pytest.approx(2.0 / 3 * 3, abs=3e-3)
    assert "n_active_checks" not in x.cfg.expt
    x.analyze()


def test_dual_rail_ramsey_phase_sweep(cfg):
    from mmlab.experiments.dual_rail.dual_rail_ramsey import DualRailRamseyExperiment
    ds = cfg.device.storage._ds_storage
    x = make(cfg, DualRailRamseyExperiment, **DR, start=0.5, step=0.5, expts=5, ramsey_freq=-0.5,
             initial_ramsey_phase=10, ac_stark_rate=0.1)
    d = x.acquire()
    assert d["avgi_+"].shape == (2, 5) and d["i0_+"].shape == (5, REPS * 2)
    p = x.prog
    assert phases(p, "dr_ramsey_hpi") == pytest.approx(10 - 360 * 0.4 * 0.5 * np.arange(5), abs=1e-2)
    assert p.pulses["dr_ramsey_hpi"].gen_chs == [cfg.hw.soc.dacs.flux_low.ch[0]]
    assert p.get_pulse_param("dr_ramsey_hpi", "freq") == pytest.approx(ds.get_freq("M1-S1"), abs=1e-3)
    assert p.get_pulse_param("dr_ramsey_hpi", "gain") == pytest.approx(ds.get_gain("M1-S1") / FULL, abs=1e-4)
    assert p.get_pulse_param("dr_ramsey_hpi", "length") == pytest.approx(ds.get_h_pi("M1-S1"), abs=3e-3)
    (swap_in,) = with_prefix(p, "gate_swap_in_")
    assert after(steps(p), swap_in)[1:5] == [("D", 0.01), ("D", 0.01), ("D", 0.01), ("P", "dr_ramsey_hpi", 0)]
    w = _sweep_delays(p)
    assert len(w) == 1 and w[0].start == pytest.approx(0.5, abs=3e-3)
    x.analyze()


def test_dual_rail_ramsey_checks_and_echo(cfg):
    from mmlab.experiments.dual_rail.dual_rail_ramsey import DualRailRamseyExperiment
    x = make(cfg, DualRailRamseyExperiment, **DR, start=0.6, step=0.6, expts=4, ramsey_freq=0.5, n_checks=2,
             jp_phase_matrix=[[7.0]])
    x.acquire()
    p = x.prog
    assert phases(p, "dr_ramsey_hpi")[0] == pytest.approx(14.0, abs=1e-2)         # 2 checks x 7 deg
    assert len(_sweep_delays(p)) == 3 and _sweep_delays(p)[0].start == pytest.approx(0.2, abs=3e-3)
    x = make(cfg, DualRailRamseyExperiment, **DR, start=0.8, step=0.8, expts=4, ramsey_freq=0.5, n_checks=2, echoes=1,
             echo_gate="X", jp_phase_matrix=[[7.0]])
    d = x.acquire()
    p = x.prog
    assert phases(p, "dr_ramsey_hpi")[0] == pytest.approx(0.0, abs=1e-2)          # symmetric: no JP correction
    assert len(_sweep_delays(p)) == 4 and len(with_prefix(p, "jp_flux_")) == 2
    echo = p.dual_rail_gate_sequence("X", "M1-S3", "M1-S1")
    check_table(p, with_prefix(p, "echo_"), p.get_prepulse_creator(echo).pulse)
    assert d["i0_+"].shape == (4, REPS * 4) and "echo_overhead" in d and "jp_overhead" in d


def test_dual_rail_ramsey_subcycle_step_refused(cfg):
    from mmlab.experiments.dual_rail.dual_rail_ramsey import DualRailRamseyExperiment
    x = make(cfg, DualRailRamseyExperiment, **DR, start=0.5, step=0.003, expts=4, ramsey_freq=0.5, n_checks=2)
    with pytest.raises(ValueError, match="half a tProc cycle"):
        x.acquire()


# ---- fidelity checks ----------------------------------------------------------------------------------------------
def test_fidelity_checks_run_the_v2_sandbox(cfg):
    from mmlab.experiments.dual_rail.dual_rail_fidelity_checks import DualRailFidelityChecksExperiment
    from mmlab.experiments.dual_rail.dual_rail_sandbox_v2 import DualRailSandboxV2Program
    x = make(cfg, DualRailFidelityChecksExperiment, **DR, n_checks_list=[0, 2], states=["0", "+"])
    d = x.acquire()
    assert isinstance(x.prog, DualRailSandboxV2Program)
    assert d["i0_+_n2"].shape == (1, REPS * 4) and d["i0_idle_+_n2"].shape == (1, REPS * 2)
    assert d["jp_overhead"] > 0
    x.analyze()


# ---- mmlab/dual_rail_base ------------------------------------------------------------------------------------------
def test_dual_rail_base_bs_gate_and_helpers(cfg):
    from experiments.MM_dual_rail_base import MM_dual_rail_base as V1
    from mmlab.dual_rail_base import MM_dual_rail_base, MMDualRailProgramV2

    class P(MMDualRailProgramV2):
        def _initialize(self, cfg):
            self.MM_base_initialize()
            self.initialize_beam_splitter_pulse()

        def _body(self, cfg):
            self.play_bs_gate(cfg, phase=-90, times=2, wait=True)
            self.play_bs_gate(cfg, phase=270)
            self.measure_wrapper()

    p = P(SOCCFG, with_expt(cfg, bs_para=[2000.0, 3000, 0.4, 0.005], sync=True))
    (bs,) = {n for n in names(p) if n.startswith("bs_")}
    assert names(p).count(bs) == 3
    assert p.pulses[bs].gen_chs == [cfg.hw.soc.dacs.flux_high.ch[0]]
    assert p.get_pulse_param(bs, "phase") == pytest.approx(270, abs=1e-3)
    assert p.get_pulse_param(bs, "length") == pytest.approx(0.4, abs=3e-3)
    assert p.get_pulse_param(bs, "gain") == pytest.approx(3000 / FULL, abs=1e-4)
    assert after(steps(p), bs)[:6] == [("P", bs, "auto"), ("P", bs, "auto"), ("D", 0.01), ("D", 0), ("P", bs, "auto"),
                                       ("D", 0)]
    h = MM_dual_rail_base(cfg, SOCCFG)
    assert h.prep_fock_state(1, [0, 2]) == V1(cfg, SOCCFG).prep_fock_state(1, [0, 2])
    assert isinstance(p, MMProgramV2) and P.prep_man_photon is V1.prep_man_photon   # v1 method resolution


def test_dual_rail_base_run_single_shot(cfg):
    from mmlab.dual_rail_base import MM_dual_rail_base
    x = make(cfg, type("E", (), {}), singleshot_reps=20, singleshot_active_reset=False, singleshot_man_reset=False,
             singleshot_storage_reset=False, span=None, active_reset=False, prepulse=False, gate_based=False,
             check_f=False)
    data = MM_dual_rail_base(cfg, SOCCFG).run_single_shot(x, {}, progress=False)
    assert data["Ig"].shape == (20,) and data["Ie"].shape == (20,) and "fids" in data
