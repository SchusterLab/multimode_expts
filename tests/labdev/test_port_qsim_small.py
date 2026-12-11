"""Ports: the small qsim experiments (sideband amplitude Rabi, Floquet gain chevron, f0-g1 flux-excursion Ramsey,
cavity T2, parity readout debugging, M reset verification, broadband ge validation, slow pi ge calibration, Floquet
off-diagonal phase calibration, flux amplitude calibration, the t2_cavity_fluxexcursion debugging programs, the
manipulate-storage multiparity chevron, Kerr, sideband Stark). Compile on the pinned config, acquire on MockQickSocV2,
check the played pulses and sweeps against v1's intent and the data shapes the v1 analysis reads."""
from __future__ import annotations

import numpy as np
import pytest

from mmlab import hw as HW
from mmlab.mock import MockQickSocV2
from mmlab.experiments.qsim.qsim_base import QsimExperiment
from tests.labdev.test_mmlab_core import SOCCFG, with_expt
from tests.labdev.test_port_qsim import (  # noqa: F401  (cfg, flat_top_cfg are fixtures)
    BASE, FULL, REPS, cfg, check_table, flat_top_cfg, ground, make, played, with_prefix,
)


def names(prog):
    return [n for n, _ in played(prog)]


def steps(prog):
    """The program as ('P', name, t) and ('D', t) entries, in order."""
    out = []
    for m in prog.macro_list:
        k = type(m).__name__
        if k == "Pulse":
            out.append(("P", m.name, m.t))
        elif k == "Delay":
            out.append(("D", m.t))
    return out


def between(prog, first, last):
    """steps from the first play of `first` to the last play of `last` (both included)."""
    s = steps(prog)
    i = next(k for k, x in enumerate(s) if x[0] == "P" and x[1] == first)
    j = max(k for k, x in enumerate(s) if x[0] == "P" and x[1] == last)
    return s[i:j + 1]


def param(prog, name, key):
    return prog.get_pulse_param(name, key)


# ---- sideband amplitude Rabi ---------------------------------------------------------------------------------------
def test_sideband_amp_rabi(flat_top_cfg):
    from experiments.qsim.sideband_amp_rabi import SidebandAmpRabiExperiment as V1
    from mmlab.experiments.qsim.sideband_amp_rabi import SidebandAmpRabiExperiment
    x = make(flat_top_cfg, cls=SidebandAmpRabiExperiment, init_stor=2, ro_stor=2, length=0.3,
             detunes=[-0.2, 0.2], gains=[1000, 2000, 3000])
    d = x.acquire()
    assert x.cfg.expt.swept_params == ["detune", "gain"]                # v1 sweep_axes: detune outer
    assert d["avgi"].shape == (2, 3) and list(d["xpts"]) == [1000, 2000, 3000] and len(d["idata"]) == 6
    p, ds = x.prog, flat_top_cfg.device.storage._ds_floquet
    row = p.floquet_row_names[1]
    assert names(p).count("sideband_amp_rabi") == 1
    assert p.pulses["sideband_amp_rabi"].gen_chs == [p.m1s_ch[1]]
    assert param(p, "sideband_amp_rabi", "freq") == pytest.approx(ds.get_freq(row) + 0.2, abs=1e-3)
    assert param(p, "sideband_amp_rabi", "gain") == pytest.approx(3000 / FULL, abs=1e-4)
    assert param(p, "sideband_amp_rabi", "length") == pytest.approx(0.3, abs=3e-3)
    assert between(p, "sideband_amp_rabi", "sideband_amp_rabi")[0][2] == "auto"
    assert steps(p)[steps(p).index(("P", "sideband_amp_rabi", "auto")) + 1] == ("D", 0.1)
    assert SidebandAmpRabiExperiment.analyze is V1.analyze


def test_sideband_amp_rabi_refuses_arb_rows(cfg):
    from mmlab.experiments.qsim.sideband_amp_rabi import SidebandAmpRabiExperiment
    x = make(cfg, cls=SidebandAmpRabiExperiment, init_stor=1, ro_stor=1, length=0.3, detunes=[0], gains=[100])
    with pytest.raises(ValueError, match="only to flat_top rows"):
        x.acquire()


# ---- Floquet gain chevron ------------------------------------------------------------------------------------------
def test_floquet_gain_chevron(cfg):
    from experiments.qsim.floquet_gain_chevron import FloquetGainChevronExperiment as V1
    from mmlab.experiments.qsim.floquet_gain_chevron import FloquetGainChevronExperiment
    x = make(cfg, cls=FloquetGainChevronExperiment, init_stor=3, ro_stor=3, scramble_sync_cycles=2,
             swept_params=["detune", "gain"], detunes=[-0.1, 0.0, 0.1], gains=[500, 1500])
    d = x.acquire()
    assert d["avgi"].shape == (3, 2) and list(d["ypts"]) == [-0.1, 0.0, 0.1] and len(d["idata"]) == 6
    p, ds = x.prog, cfg.device.storage._ds_floquet
    row = p.floquet_row_names[2]
    name = "floquet_gain_chevron"
    assert names(p).count(name) == ds.get_pi_frac(row)
    assert param(p, name, "freq") == pytest.approx(ds.get_freq(row) + 0.1, abs=1e-3)
    assert param(p, name, "gain") == pytest.approx(1500 / FULL, abs=1e-4)
    assert p.pulses[name].gen_chs == [p.m1s_ch[2]]
    gaps = [s for s in between(p, name, name) if s[0] == "D"]
    assert gaps == [("D", pytest.approx(2 / HW.V1_TPROC_MHZ))] * (ds.get_pi_frac(row) - 1)
    assert FloquetGainChevronExperiment.analyze is V1.analyze


# ---- sideband Stark -------------------------------------------------------------------------------------------------
def test_sideband_stark(cfg):
    from experiments.qsim.sideband_stark import SidebandStarkExperiment as V1
    from mmlab.experiments.qsim.sideband_stark import SidebandStarkExperiment
    x = make(cfg, cls=SidebandStarkExperiment, init_stor=2, ro_stor=2, detune=0.1, advance_phase=400.0,
             swept_params=["wait", "advance_phase"], waits=[0.5, 1.0], advance_phases=[0, 90, 400])
    d = x.acquire()
    assert d["avgi"].shape == (2, 3)
    p, ds = x.prog, cfg.device.storage._ds_floquet
    f = ds.get_freq(p.floquet_row_names[1]) + 0.1
    assert between(p, "sideband_stark_1", "sideband_stark_2") == [
        ("P", "sideband_stark_1", "auto"), ("D", 1.0), ("P", "sideband_stark_2", "auto")]
    for n in ("sideband_stark_1", "sideband_stark_2"):
        assert param(p, n, "freq") == pytest.approx(f, abs=1e-3)
        assert param(p, n, "gain") == pytest.approx(ds.get_gain(p.floquet_row_names[1]) / FULL, abs=1e-4)
    assert param(p, "sideband_stark_1", "phase") == 0
    assert param(p, "sideband_stark_2", "phase") == pytest.approx(40.0, abs=1e-3)
    assert SidebandStarkExperiment.analyze is V1.analyze


def test_sideband_stark_amplification(cfg):
    from experiments.qsim.sideband_stark import SidebandStarkAmplificationExperiment as V1
    from mmlab.experiments.qsim.sideband_stark import SidebandStarkAmplificationExperiment
    x = make(cfg, cls=SidebandStarkAmplificationExperiment, stor_A=1, stor_B=2, n_pulse=3, scramble_sync_cycles=2,
             swept_params=["advance_phase"], advance_phases=[0.0, 5.0])
    d = x.acquire()
    assert d["avgi"].shape == (2,)
    p, ds = x.prog, cfg.device.storage._ds_floquet
    half_a = ds.get_pi_frac(p.floquet_row_names[0]) // 2
    seq = names(p)
    i = seq.index("stark_amp_A")
    core = seq[i:i + 2 * half_a + 6]
    assert core == ["stark_amp_A"] * half_a + ["stark_amp_B0", "stark_amp_B180"] * 3 + ["stark_amp_A_adv"] * half_a
    assert param(p, "stark_amp_B0", "phase") == 0 and param(p, "stark_amp_B180", "phase") == pytest.approx(180)
    assert param(p, "stark_amp_A_adv", "phase") == pytest.approx(2 * 3 * 5.0)
    assert p.pulses["stark_amp_A"].gen_chs == [p.m1s_ch[0]] and p.pulses["stark_amp_B0"].gen_chs == [p.m1s_ch[1]]
    gap = ("D", pytest.approx(2 / HW.V1_TPROC_MHZ))
    assert between(p, "stark_amp_B0", "stark_amp_B180")[:4] == [
        ("P", "stark_amp_B0", "auto"), gap, ("P", "stark_amp_B180", "auto"), gap]
    assert SidebandStarkAmplificationExperiment.analyze is V1.analyze


def test_sideband_stark_amplification_gaps(cfg, capsys):
    from mmlab.experiments.qsim.sideband_stark import SidebandStarkAmplificationProgram
    c = with_expt(cfg, **dict(BASE, stor_A=1, stor_B=2, n_pulse=1, advance_phase=0.0))
    p = SidebandStarkAmplificationProgram(SOCCFG, c)          # no scramble_sync_cycles: back to back, warned
    assert between(p, "stark_amp_B0", "stark_amp_B180") == [("P", "stark_amp_B0", "auto"),
                                                            ("P", "stark_amp_B180", "auto")]
    assert "NO GAP" in capsys.readouterr().out
    with pytest.raises(ValueError, match="sync_all\\(None\\)"):
        SidebandStarkAmplificationProgram(SOCCFG, with_expt(cfg, **dict(
            BASE, stor_A=1, stor_B=2, n_pulse=1, advance_phase=0.0, use_legacy_branch=True,
            include_10cycles_buffer=True)))


# ---- Floquet off-diagonal phase calibration ----------------------------------------------------------------------
def test_floquet_offdiag_phasecal(flat_top_cfg):
    from experiments.qsim.floquet_offdiag_phasecal import FloquetPhaseCalExperiment as V1
    from mmlab.experiments.qsim.floquet_offdiag_phasecal import FloquetPhaseCalExperiment
    x = make(flat_top_cfg, cls=FloquetPhaseCalExperiment, init_stor=1, ro_stor=1, stor_row=1, stor_col=2,
             stor_idle=3, swept_params=["length", "advance_phase"], lengths=[0.1, 0.2], advance_phases=[0, 30])
    d = x.acquire()
    assert d["avgi"].shape == (2, 2)
    p, ds = x.prog, flat_top_cfg.device.storage._ds_floquet
    rows = p.floquet_row_names
    groups = [n for n in names(p) if n.startswith("phasecal_")]
    kinds = [g.split("_")[1] for g in groups]
    n_row, n_idle = ds.get_pi_frac(rows[0]) // 2, ds.get_pi_frac(rows[2])
    assert kinds == ["row"] * n_row + ["idle"] * n_idle + ["col"] + ["idle"] * n_idle + ["row"] * n_row
    first_row, last_row = groups[0], groups[-1]
    col = groups[n_row + n_idle]
    assert param(p, col, "length") == pytest.approx(0.2, abs=3e-3) and p.pulses[col].gen_chs == [p.m1s_ch[1]]
    assert param(p, first_row, "phase") == 0 and param(p, last_row, "phase") == pytest.approx(30)
    assert param(p, groups[n_row], "length") == pytest.approx(ds.get_len(rows[2]), abs=3e-3)
    assert FloquetPhaseCalExperiment.analyze is V1.analyze


def test_floquet_offdiag_phasecal_shared_dict(flat_top_cfg):
    """v1 changed m1s_kwargs in place: with stor_col == stor_idle the second idle group has the column length."""
    from mmlab.experiments.qsim.floquet_offdiag_phasecal import FloquetPhaseCalProgram
    p = FloquetPhaseCalProgram(SOCCFG, with_expt(flat_top_cfg, **dict(
        BASE, stor_row=1, stor_col=3, stor_idle=3, length=0.15, advance_phase=0)))
    groups = list(dict.fromkeys(n for n in names(p) if n.startswith("phasecal_idle")))
    assert len(groups) == 2
    own = flat_top_cfg.device.storage._ds_floquet.get_len(p.floquet_row_names[2])
    assert param(p, groups[0], "length") == pytest.approx(own, abs=3e-3)
    assert param(p, groups[1], "length") == pytest.approx(0.15, abs=3e-3)


# ---- cavity T2 -----------------------------------------------------------------------------------------------------
def test_qsim_cavity_t2(cfg):
    from experiments.qsim.qsim_cavity_t2 import QsimCavityT2Experiment as V1
    from mmlab.experiments.qsim.qsim_cavity_t2 import QsimCavityT2Experiment
    x = make(cfg, cls=QsimCavityT2Experiment, init_stor=2, ro_stor=2, postpulse=False, ramsey_freq=0.7,
             swept_params=["wait"], waits=[0.5, 1.2345])
    d = x.acquire()
    assert d["avgi"].shape == (2,) and list(d["xpts"]) == [0.5, 1.2345]
    p = x.prog
    w = p.cycles2us(p.us2cycles(1.2345))
    assert w != 1.2345 and abs(w - 1.2345) < p.cycles2us(1)
    seq = [["storage", "M1-S2", "pi", 0], ["multiphoton", "f0-g1", "pi", 0], ["multiphoton", "e0-f0", "pi", 0],
           ["multiphoton", "g0-e0", "hpi", (360 * 0.7 * w) % 360]]
    check_table(p, with_prefix(p, "t2_readout_"), p.get_prepulse_creator(seq).pulse)
    s = steps(p)
    k = next(i for i, x in enumerate(s) if x[0] == "P" and x[1].startswith("t2_readout_"))
    assert ("D", pytest.approx(w)) in s[k - 4:k]
    assert names(p)[-1] == "readout" and not with_prefix(p, "post_")
    assert QsimCavityT2Experiment.analyze is V1.analyze and QsimCavityT2Experiment.display is V1.display


# ---- parity readout debugging ---------------------------------------------------------------------------------------
def test_parity_readout_debugging(cfg):
    from mmlab.experiments.qsim.parity_readout_debugging import ParityReadoutDebuggingProgram
    x = make(cfg, program=ParityReadoutDebuggingProgram, readout="parity", postpulse=False)
    d = x.acquire()
    assert d["avgi"].shape == (2,)
    p = x.prog
    check_table(p, with_prefix(p, "test_"), p.get_prepulse_creator([["qubit", "ge", "pi", 0], ["man", "M1", "pi", 0]]).pulse)
    seq = names(p)
    assert seq.index(with_prefix(p, "test_")[-1]) < seq.index("hpi_qubit_ge") and seq[-1] == "readout"


# ---- f0-g1 flux-excursion Ramsey ----------------------------------------------------------------------------------
def test_man_f0g1_ramsey_flat_top(cfg):
    from mmlab.experiments.qsim.man_f0g1_ramsey import ManF0g1FluxExcursionRamseyProgram
    x = make(cfg, program=ManF0g1FluxExcursionRamseyProgram, prepulse=False, postpulse=False, kerr_freq=300.0,
             kerr_gain=1000, kerr_length=1.0, do_virtual_ramsey=True, virtual_ramsey_freq=0.25)
    x.acquire()
    p = x.prog
    prep = [["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0], ["man", "M1", "hpi", 0]]
    check_table(p, with_prefix(p, "Prep_and_Manipulate_half_pi"), p.get_prepulse_creator(prep).pulse)
    kerr = [[300.0], [1000], [1.0], [0], [1], ["flat_top"], [0.005]]
    check_table(p, with_prefix(p, "KerrEng_"), kerr)
    closing = [["man", "M1", "hpi", 90.0], ["qubit", "ef", "pi", 0]]          # 0.25 MHz x 1 us x 360
    check_table(p, with_prefix(p, "Manipulate_half_pi"), p.get_prepulse_creator(closing).pulse)
    seq = names(p)
    assert seq.index(with_prefix(p, "KerrEng_")[0]) < seq.index(with_prefix(p, "Manipulate_half_pi")[0])


@pytest.mark.parametrize("v1_clock", [True, False])
def test_man_f0g1_ramsey_const(cfg, v1_clock):
    from mmlab.experiments.qsim.man_f0g1_ramsey import ManF0g1FluxExcursionRamseyProgram
    x = make(cfg, program=ManF0g1FluxExcursionRamseyProgram, postpulse=True, kerr_freq=300.0, kerr_gain=1000,
             kerr_length=1.0, use_flat_top=False, kerr_v1_length_clock=v1_clock)
    x.acquire()
    p = x.prog
    want = round(430.08) / 399.36 if v1_clock else 1.0                       # v1: tProc cycles in the gen register
    assert param(p, "KerrEng_const", "length") == pytest.approx(want, abs=3e-3)
    assert p.pulses["KerrEng_const"].gen_chs == [1]
    assert not with_prefix(p, "Manipulate_half_pi") and with_prefix(p, "post_")


def test_man_f0g1_ramsey_use_clock(cfg):
    from mmlab.experiments.qsim.man_f0g1_ramsey import ManF0g1FluxExcursionRamseyProgram
    x = make(cfg, program=ManF0g1FluxExcursionRamseyProgram, postpulse=False, kerr_freq=300.0, kerr_gain=1000,
             kerr_length=2, use_flat_top=False, use_clock=True, do_virtual_ramsey=True, virtual_ramsey_freq=10.0)
    x.acquire()
    p = x.prog
    assert param(p, "KerrEng_const", "length") == pytest.approx(3 / 399.36, abs=1e-4)    # max(2, 3) gen cycles
    closing = [["man", "M1", "hpi", (10.0 * 2 / HW.V1_TPROC_MHZ * 360) % 360], ["qubit", "ef", "pi", 0]]
    check_table(p, with_prefix(p, "Manipulate_half_pi"), p.get_prepulse_creator(closing).pulse)


# ---- manipulate reset verification ----------------------------------------------------------------------------------
def test_man_reset_verification(cfg):
    from mmlab.experiments.qsim.man_reset_verification import ManActiveResetVerificationProgram
    pre = [[4000.0], [500], [0.1], [0], [2], ["const"], [0.0]]
    x = make(cfg, program=ManActiveResetVerificationProgram, active_reset=True, pre_selection_reset=True,
             man_reset=True, prep_man_photons=2, pre_reset_pulse=pre, prepulse=True, pre_sweep_pulse=pre,
             postpulse=False, respond=ground)
    d = x.acquire()
    p = x.prog
    assert x.cfg.read_num == 4 and d["idata"][0].shape == (REPS * 4,) and np.all(np.isfinite(d["avgi"]))
    check_table(p, with_prefix(p, "prep_man_1_initializer"), p.get_prepulse_creator(p.prep_man_photon(2)).pulse)
    seq = names(p)
    pr, pre_name = with_prefix(p, "pre_reset")[0], with_prefix(p, "pre")
    first_reset = [n for n in seq if n.startswith("mreset")][0]
    assert seq.index(with_prefix(p, "prep_man_1_initializer")[-1]) < seq.index(pr) < seq.index(first_reset)
    assert seq.index(pre_name[-1]) > seq.index(first_reset) and seq[-1] == "readout"
    assert not hasattr(p, "m1s_kwargs")                    # v1's initialize: no Floquet rows


# ---- broadband ge validation ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("case, extra", [(0, 0), (1, 1), (2, 1), (3, 2), (4, 4), (5, 5)])
def test_broadband_ge_validation(cfg, case, extra):
    from mmlab.experiments.qsim.broadband_ge_validation import BroadbandGeValidationProgram
    x = make(cfg, program=BroadbandGeValidationProgram, validation_photon_number=1, validation_case=case,
             validation_inverse_pairs=2, swept_params=["validation_case"], validation_cases=[case])
    x.acquire()
    p = x.prog
    seq = p.prep_man_photon(1)
    if case in (1, 3, 5):
        seq.append(["multiphoton", "g1-e1", "pi", 0.0])
    if case in (2, 3):
        seq.append(["qubit", "ge_broadband", "pi", 0.0])
    elif case in (4, 5):
        seq += [["qubit", "ge_broadband", "pi", 0.0], ["qubit", "ge_broadband", "pi", 180.0]] * 2
    assert len(seq) == 3 + extra
    check_table(p, with_prefix(p, "ge_broadband_validation_"), p.get_prepulse_creator(seq).pulse)
    assert names(p)[-1] == "readout" and names(p).count("readout") == 1


def test_broadband_ge_validation_refuses(cfg):
    from mmlab.experiments.qsim.broadband_ge_validation import BroadbandGeValidationProgram
    with pytest.raises(ValueError, match="validation_case"):
        BroadbandGeValidationProgram(SOCCFG, with_expt(cfg, **dict(BASE, validation_photon_number=0,
                                                                     validation_case=6)))


# ---- slow pi ge calibration ----------------------------------------------------------------------------------------
def test_slow_pi_ge_length_rabi(cfg):
    from mmlab.experiments.qsim.slow_pi_ge_calibration import SlowPiGeLengthRabiProgram
    x = make(cfg, program=SlowPiGeLengthRabiProgram, swept_params=["length_to_sweep"], length_to_sweeps=[0.5, 2.0])
    d = x.acquire()
    assert d["avgi"].shape == (2,)
    p, s = x.prog, cfg.device.qubit.pulses.slow_pi_ge
    table = [[cfg.device.qubit.f_ge[0]], [s.gain[0]], [2.0], [0], [2], [s.type[0]], [s.sigma[0]]]
    (name,) = with_prefix(p, "slow_ge_rabi")
    assert param(p, name, "length") == pytest.approx(2.0, abs=3e-3)
    assert param(p, name, "freq") == pytest.approx(table[0][0], abs=1e-3) and p.pulses[name].gen_chs == [2]


def test_slow_pi_ge_ramsey(cfg):
    from mmlab.experiments.qsim.slow_pi_ge_calibration import SlowPiGeRamseyProgram
    x = make(cfg, program=SlowPiGeRamseyProgram, hpi_length=0.2, ramsey_freq=0.3, swept_params=["wait_time"],
             wait_times=[0.0, 1.5])
    d = x.acquire()
    assert d["avgi"].shape == (2,)
    p, s = x.prog, cfg.device.qubit.pulses.slow_pi_ge
    assert between(p, "slow_pi_ge_ramsey_1", "slow_pi_ge_ramsey_2") == [
        ("P", "slow_pi_ge_ramsey_1", "auto"), ("D", 1.5), ("P", "slow_pi_ge_ramsey_2", "auto")]
    for n in ("slow_pi_ge_ramsey_1", "slow_pi_ge_ramsey_2"):
        assert param(p, n, "length") == pytest.approx(0.2, abs=3e-3)
        assert param(p, n, "gain") == pytest.approx(s.gain[0] / FULL, abs=1.01 / FULL)
        assert param(p, n, "freq") == pytest.approx(cfg.device.qubit.f_ge[0], abs=1e-3)
    assert param(p, "slow_pi_ge_ramsey_2", "phase") == pytest.approx((360 * 0.3 * 1.5) % 360, abs=1e-3)
    c = with_expt(cfg, **dict(BASE, hpi_length=0.2, ramsey_freq=0.3, wait_time=1.0))
    c.device.qubit.pulses.slow_pi_ge.type = ["gauss"]
    with pytest.raises(ValueError, match="must be flat_top"):
        SlowPiGeRamseyProgram(SOCCFG, c)


# ---- flux amplitude calibration and the t2_cavity_fluxexcursion programs ---------------------------------------------
FLUX = dict(freq=2000.0, gain=1000, length=1.0, flux_freq=500.0, flux_drive_gain=500, flux_deg=45.0)


@pytest.mark.parametrize("v1_clock", [True, False])
def test_flux_amplitude_calibration(cfg, v1_clock):
    from mmlab.experiments.qsim.flux_amplitude_calibration import FluxDriveF0g1SpectroscopyProgram
    x = make(cfg, program=FluxDriveF0g1SpectroscopyProgram, modulate_flux_at_init=True, modulate_flux_at_core=True,
             flux_v1_length_clock=v1_clock, swept_params=["freq"], freqs=[1990.0, 2000.0], **{
                 k: v for k, v in FLUX.items() if k != "freq"})
    d = x.acquire()
    assert d["avgi"].shape == (2,)
    p = x.prog
    flux_len = round(430.08) / 399.36 if v1_clock else 1.0
    for n in ("flux_modulation_periodic", "flux_modulation"):
        assert p.pulses[n].gen_chs == [1]
        assert param(p, n, "length") == pytest.approx(flux_len, abs=3e-3)
        assert param(p, n, "freq") == pytest.approx(500.0, abs=1e-3)
        assert param(p, n, "gain") == pytest.approx(500 / FULL, abs=1e-4)
    assert param(p, "flux_modulation", "phase") == pytest.approx(45.0) and param(p, "flux_modulation_periodic", "phase") == 0
    assert p.pulses["flux_modulation_periodic"].get_wavenames() and "periodic" in str(vars(p._get_wave(
        p.pulses["flux_modulation_periodic"].get_wavenames()[0])))
    assert p.pulses["f0g1_probe"].gen_chs == [0]
    assert param(p, "f0g1_probe", "freq") == pytest.approx(2000.0, abs=1e-3)
    assert param(p, "f0g1_probe", "length") == pytest.approx(1.0, abs=3e-3)
    seq = names(p)
    assert seq.index("flux_modulation_periodic") < seq.index("phrst_1")           # init, then every shot's reset
    load = with_prefix(p, "Load_Manipulate")
    check_table(p, load, p.get_prepulse_creator(p.prep_man_photon(1)[0:2]).pulse)
    assert between(p, "flux_modulation", "f0g1_probe") == [("P", "flux_modulation", "auto"),
                                                          ("P", "f0g1_probe", "auto")]   # start together


def test_t2_cavity_fluxexcursion_programs(cfg):
    from mmlab.experiments.qsim import kerr
    from mmlab.experiments.qsim import t2_cavity_fluxexcursion as t2
    assert t2.KerrCavityRamseyExperiment is kerr.KerrCavityRamseyExperiment
    x = make(cfg, program=t2.Qsimf0g1Sepctroscopy, modulate_flux=True, modulate_flux_at_core=True, **FLUX)
    x.acquire()
    p = x.prog
    assert "flux_modulation_periodic" in names(p) and "flux_modulation" not in names(p)
    x = make(cfg, program=t2.ActiveResetVerificationProgram, readout="wigner", wigner_alpha=0.5, postpulse=False,
             phase_second_pulse=180)
    x.acquire()
    p = x.prog
    check_table(p, with_prefix(p, "prep_man_1"), p.get_prepulse_creator(p.prep_man_photon(1)).pulse)
    assert all(k["style"] == "flat_top" and k["envelope"] is None for k in p.m1s_kwargs)
    assert [n for n in names(p) if n.startswith("displace")]
    with pytest.raises(NotImplementedError, match="SidebandScrambleProgram"):
        t2.SidebandScrambleDarkProgram(SOCCFG, with_expt(cfg, **BASE))


# ---- Kerr --------------------------------------------------------------------------------------------------------
def test_kerr_wait_and_eng(cfg):
    from mmlab.experiments.qsim.kerr import KerrEngBaseProgram, KerrStarkProgram, KerrWaitProgram
    x = make(cfg, program=KerrWaitProgram, swept_params=["wait_us_time"], wait_us_times=[0.5, 3.0])
    x.acquire()
    s = steps(x.prog)
    i = max(k for k, e in enumerate(s) if e[0] == "P" and e[1].startswith("pre_"))
    assert ("D", 3.0) in s[i:i + 6]
    kw = dict(kerr_gain=1000, kerr_detune=0.3, kerr_length=1.0, qubit_drive_pulse=[False, 0.0, 0, 0.0, 0.0])
    x = make(cfg, program=KerrEngBaseProgram, **kw)
    x.acquire()
    p = x.prog
    check_table(p, with_prefix(p, "kerr_"), [[cfg.device.qubit.f_ge[0] + 0.3], [1000], [1.0], [0], [2], ["flat_top"],
                                            [cfg.device.qubit.ramp_sigma[0]]])
    with pytest.raises(ValueError, match="qubit_drive_pulse"):
        KerrEngBaseProgram(SOCCFG, with_expt(cfg, **dict(BASE, **dict(kw, qubit_drive_pulse=[True, 1, 1, 1, 1]))))
    x = make(cfg, program=KerrStarkProgram, **kw)
    with pytest.raises(RuntimeError, match="triggers"):          # plays no readout, as v1
        x.acquire()


KERR_RAMSEY = dict(
    ramsey_freq=4.0, kerr_gain=0, kerr_detune=0.0, kerr_length=0.5, displace_gain=1000, man_mode_no=1,
    prep_e_first=False, parity_meas=True, storage_ramsey=[False, 2, True], man_ramsey=[False, 0],
    coupler_ramsey=False, custom_coupler_pulse=None, echoes=[False, 0], prepulse=False, postpulse=False,
    gate_based=False, pre_sweep_pulse=[], post_sweep_pulse=[], user_defined_pulse=[True, 5000.0, 2000, 0.02, 0, 4],
    kerr_drive_type="man-qubit",
)


def test_kerr_cavity_ramsey_displacement(cfg):
    from experiments.qsim.kerr import KerrCavityRamseyExperiment as V1
    from mmlab.experiments.qsim.kerr import KerrCavityRamseyExperiment
    x = make(cfg, cls=KerrCavityRamseyExperiment, swept_params=["displace_gain", "kerr_length"],
             displace_gains=[500, 1000], kerr_lengths=[0.25, 0.5, 0.75], **KERR_RAMSEY)
    d = x.acquire()
    assert d["avgi"].shape == (2, 3) and list(d["xpts"]) == [0.25, 0.5, 0.75]
    p = x.prog
    users = [n for n in names(p) if n.startswith("user_test")]
    assert len(users) == 2
    for n in users:
        assert p.pulses[n].gen_chs == [3] and param(p, n, "freq") == pytest.approx(5000.0, abs=1e-3)
        assert param(p, n, "gain") == pytest.approx(1000 / FULL, abs=1e-4)
    assert param(p, users[0], "phase") == 0
    assert param(p, users[1], "phase") == pytest.approx((4.0 * 0.75 * 360) % 360, abs=1e-3)
    (k,) = with_prefix(p, "KerrEng_")                       # zero-gain flat_top: played (only const rows are waits)
    assert p.pulses[k].gen_chs == [0] and param(p, k, "length") == pytest.approx(0.75, abs=3e-3)
    assert param(p, k, "freq") == pytest.approx(cfg.device.multiphoton["pi"]["fn-gn+1"]["frequency"][0], abs=1e-3)
    s = cfg.device.qubit.pulses.slow_pi_ge
    assert names(p)[-2:] == ["slow_pi_ge", "readout"]
    assert param(p, "slow_pi_ge", "length") == pytest.approx(s.length[0], abs=3e-3)
    seq = names(p)
    assert seq.index(users[0]) < seq.index(k) < seq.index(users[1])
    assert KerrCavityRamseyExperiment.analyze is V1.analyze and KerrCavityRamseyExperiment.display is V1.display


@pytest.mark.parametrize("kind", ["man-qubit", "man-coupler"])
def test_kerr_cavity_ramsey_storage_replays_last_pulse(cfg, kind):
    """v1 pulse(flux_ch) with no register writes: the second Ramsey pulse replays the last pulse on that line, the
    storage swap, or the Kerr drive when that drive is on the same line (man-coupler on flux_low, the pinned config's
    storage swaps are on gen 1 too)."""
    from mmlab.experiments.qsim.kerr import KerrCavityRamseyProgram
    e = dict(KERR_RAMSEY, storage_ramsey=[True, 2, True], user_defined_pulse=[False, 0, 0, 0.02, 0, 4],
             kerr_drive_type=kind, kerr_gain=300)
    x = make(cfg, program=KerrCavityRamseyProgram, **e)
    x.acquire()
    p = x.prog
    (swap,) = set(with_prefix(p, "Storage2"))
    (k,) = set(with_prefix(p, "KerrEng_"))
    assert p.pulses[swap].gen_chs == [1]
    seq = names(p)
    i = seq.index(k)
    assert seq[i + 1] == (swap if kind == "man-qubit" else k)
    parity = with_prefix(p, "ParityMeas")
    assert len(parity) == 2 and seq[-1] == "readout" and "slow_pi_ge" not in seq


def test_kerr_cavity_ramsey_refusals(cfg):
    from mmlab.experiments.qsim.kerr import KerrCavityRamseyProgram
    with pytest.raises(ValueError, match="cant handle channel"):
        KerrCavityRamseyProgram(SOCCFG, with_expt(cfg, **dict(BASE, **dict(
            KERR_RAMSEY, user_defined_pulse=[True, 5000.0, 2000, 0.02, 0, 6]))))
    with pytest.raises(ValueError, match="echoes"):
        KerrCavityRamseyProgram(SOCCFG, with_expt(cfg, **dict(BASE, **dict(KERR_RAMSEY, echoes=[True, 1]))))


# ---- manipulate-storage multiparity chevron (QsimRProgram) -------------------------------------------------------------
def test_man_stor_multiparity_chevron(cfg):
    from experiments.qsim.man_stor_multiparity_chevron import ManStorMultiparityChevronRExperiment as V1
    from mmlab.experiments.qsim.man_stor_multiparity_chevron import ManStorMultiparityChevronRExperiment
    lengths = [0.2, 0.4, 0.6]
    x = make(cfg, cls=ManStorMultiparityChevronRExperiment, readout="multiparity", start=510.0, step=0.5, expts=4,
             swap_stor=2, custom_scramble_lengths=lengths, custom_scramble_phase=30.0)
    d = x.acquire()
    assert x.cfg.read_num == 2
    assert d["avgi"].shape == (4, 3) and list(d["xpts"]) == lengths
    assert np.allclose(d["ypts"], 510.0 + 0.5 * np.arange(4))
    assert len(d["idata"]) == 12 and d["idata"][0].shape == (REPS * 2,)
    p = x.prog
    ds = cfg.device.storage._ds_storage
    assert p.pulses["chevron_swap"].gen_chs == [1]
    assert np.allclose(p.get_pulse_param("chevron_swap", "freq", as_array=True), 510.0 + 0.5 * np.arange(4), atol=1e-3)
    assert param(p, "chevron_swap", "gain") == pytest.approx(ds.get_gain("M1-S2") / FULL, abs=1.01 / FULL)
    assert param(p, "chevron_swap", "phase") == pytest.approx(30.0)
    assert param(p, "chevron_swap", "length") == pytest.approx(0.6, abs=3e-3)
    assert names(p).count("readout") == 2
    seq = names(p)
    assert seq.index(with_prefix(p, "pre_")[-1]) < seq.index("chevron_swap") < seq.index(
        with_prefix(p, "multiparity_readout")[0])
    assert ManStorMultiparityChevronRExperiment.analyze is V1.analyze


def test_man_stor_multiparity_chevron_shot_order(cfg):
    """idata[f * n_lengths + k]: the shots of frequency f, length k, in v1 order (shot by shot, reads within)."""
    from mmlab.experiments.qsim.man_stor_multiparity_chevron import ManStorMultiparityChevronRExperiment

    def tagged(n, reads):
        a = np.zeros((REPS, 3, reads[0], 2), dtype=np.int64)
        a[..., 0] = (np.arange(REPS)[:, None, None] * 100 + np.arange(3)[None, :, None] * 10
                     + np.arange(reads[0])[None, None, :])
        return [a.reshape(-1, 2)]
    x = make(cfg, cls=ManStorMultiparityChevronRExperiment, readout="multiparity", start=510.0, step=0.5, expts=3,
             swap_stor=2, custom_scramble_lengths=[0.2, 0.4], respond=tagged)
    d = x.acquire()
    L = x.prog.readout_lengths_adc[0]
    got = np.asarray(d["idata"][2 * 2 + 1]) * L                          # frequency 2, length 1
    want = (np.arange(REPS)[:, None] * 100 + 20 + np.arange(2)[None, :]).ravel()
    assert np.allclose(got, want)
    x = make(cfg, cls=ManStorMultiparityChevronRExperiment, start=510.0, step=0.5, expts=3, swap_stor=2,
             custom_scramble_lengths=[0.2])
    x.cfg.expt.rounds = 2
    with pytest.raises(ValueError, match="rounds=1"):
        x.acquire()


def test_programs_are_v2(cfg):
    """Every port in this set runs on the v2 QsimExperiment (v1 programs are refused there)."""
    from mmlab.base import MMProgramV2
    import importlib
    mods = ["sideband_amp_rabi", "floquet_gain_chevron", "man_f0g1_ramsey", "qsim_cavity_t2",
            "parity_readout_debugging", "man_reset_verification", "broadband_ge_validation", "slow_pi_ge_calibration",
            "floquet_offdiag_phasecal", "flux_amplitude_calibration", "t2_cavity_fluxexcursion",
            "man_stor_multiparity_chevron", "kerr", "sideband_stark"]
    for m in mods:
        mod = importlib.import_module(f"mmlab.experiments.qsim.{m}")
        progs = [v for k, v in vars(mod).items() if k.endswith("Program") or k == "Qsimf0g1Sepctroscopy"]
        assert progs and all(issubclass(v, MMProgramV2) for v in progs), m
        for k, v in vars(mod).items():
            if k.endswith("Experiment") and isinstance(v, type) and v.__module__.startswith("mmlab"):
                assert issubclass(v, QsimExperiment), (m, k)
