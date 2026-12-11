"""Ports of the MBR job experiments and the Stark / storage phase calibrations (mmlab/experiments/qsim/: mbr_time_trace,
mbr_ortho_column, mbr_stark_cal, storage_swap_phase_cal, sideband_stark_shift_cal) and the v2 campaign planning
(mmlab/experiments/qsim/mbr_campaign.py).

Programs compile on the pinned config sets and acquire on MockQickSocV2. v1's intent is checked two ways: by v1's own
code where it can run offline (v1 Floquet methods and the v1 sideband-Stark core_pulses on the recording stand-in of
test_port_floquet.py, whose recorded register instructions are executed), and by the values v1's code computes
(pulse tables from get_prepulse_creator, ds_storage rows, deg2reg). The data the v1 analysis reads is checked by running
the inherited v1 analyze() on the mock data, and by assembling the jobs with the v1 assembled classes."""
from __future__ import annotations

import warnings
from copy import deepcopy

import numpy as np
import pytest

from experiments.qsim import mbr_ortho_column as v1_ortho
from experiments.qsim import mbr_stark_cal as v1_stark
from experiments.qsim import mbr_time_trace as v1_trace
from experiments.qsim import floquet_train as v1_floquet
from experiments.qsim import sideband_stark_shift_cal as v1_ssc
from experiments.qsim.notebook_helpers.defaults import (
    ACTIVE_RESET_DEFAULTS, FLOQUET_DEFAULTS, MEASUREMENT_CONFIG_DEFAULTS)
from experiments.qsim.sideband_stark import SidebandStarkAmplificationExperiment as V1StarkAmpExperiment
from mmlab import config
from mmlab import floquet_timing as FT
from mmlab.experiments.qsim import mbr_campaign as C
from mmlab.experiments.qsim import sideband_stark_shift_cal as ssc
from mmlab.experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment, MBROrthoColumnProgram
from mmlab.experiments.qsim.mbr_ramsey import encoder_pads_us as ramsey_pads
from mmlab.experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment, MBRStarkCalProgram, RAMSEY_PHASES
from mmlab.experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment, MBRTimeTraceProgram
from mmlab.experiments.qsim.qsim_base import QsimExperiment
from mmlab.experiments.qsim.storage_swap_phase_cal import StorageSwapPhaseAccumulationProgram
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt
from tests.labdev.test_port_floquet import V1Recorder, floquet_pulses, v1_scramble, v1_set_phases
from tests.labdev.test_port_qsim import check_table

STORS = [1, 2, 3, 4]
REPS = 10
FULL = 32766
BASE = dict(init_stor=0, ro_stor=0, prepulse=False, postpulse=False, init_fock=True, parity_fast=False,
            active_reset=False, check_tproc_timing=False)


@pytest.fixture(scope="module", params=["preload_current", "august_n3"])
def cfg(request):
    """Both pinned sets, as v1's tests/test_mbr_acquire_mock.py: preload_flattop rows and gauss rows."""
    return config.pinned(request.param)


@pytest.fixture(scope="module")
def pcfg():
    return config.pinned()


@pytest.fixture(autouse=True)
def no_v1_firmware_check(monkeypatch):
    """v1's per-train timing warning reads the v1 firmware source, which is not installed here."""
    monkeypatch.setattr(v1_floquet, "warn_if_tproc_falls_behind_floquet_train", lambda *a, **k: None)


def toy(n, reads):
    """Every read in g (far below the threshold), with spread, so averages differ between points."""
    rng = np.random.default_rng(len(reads) * 1000 + n)
    return [np.stack([rng.integers(-2 * 10 ** 6, -10 ** 6, n * r), rng.integers(-10 ** 5, 10 ** 5, n * r)], axis=1)
            for r in reads]


def campaign():
    return C.build_campaign(FLOQUET_DEFAULTS, ACTIVE_RESET_DEFAULTS, MEASUREMENT_CONFIG_DEFAULTS, modes=STORS,
                            reps=REPS)


def job(cls, cfg, override, **extra):
    e = C._campaign_expt(campaign(), override)
    e.update(extra)
    return C.job_experiment(cls, cfg, SOCCFG, e, soc=MockQickSocV2(SOCCFG, respond=toy))


def acquired(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        x.acquire()
    return x


def post_table(prog, encoder_pulses, analyzer_deg, disorder=None):
    """The decoder table v1's body builds: inverse pulses (+ each storage's disorder phase, in swap_stors order), the
    analyzer half-pi, the waits."""
    pulses = prog._get_inverse_pulses(encoder_pulses)
    if disorder is not None:
        for p in pulses:
            if p[0] == "storage":
                p[3] = prog._mod360(p[3] + disorder[STORS.index(prog._storage_mode_from_pulse_name(p[1]))])
    pulses.append(["qubit", "ge", "hpi", prog._mod360(analyzer_deg)])
    return prog.get_prepulse_creator(prog._add_wait_after_storage_pulses(pulses)).pulse


def names(prog, prefix):
    return [m.name for m in prog.macro_list if type(m).__name__ == "Pulse" and m.name.startswith(prefix)]


def check_v1_class(v2, v1):
    """Analysis, display and job planning are v1's; acquire is the v2 QsimExperiment's."""
    for meth in ("analyze", "display", "job_config"):
        assert getattr(v2, meth) is getattr(v1, meth) or getattr(v2, meth).__func__ is getattr(v1, meth).__func__
    assert v2.acquire is QsimExperiment.acquire
    assert issubclass(v2, v1)


# ---- MBR time trace --------------------------------------------------------------------------------------------
def test_time_trace(cfg):
    o = (0, 1, 0, 0, 1)
    x = acquired(job(MBRTimeTraceExperiment, cfg,
                     MBRTimeTraceExperiment.job_config(o, o, [0, 3], STORS, phase_per_cycle_deg=7.5,
                                                       detunings=[0.0, 0.2, 0.0, -0.3], sync_cycles=2, reps=REPS)))
    check_v1_class(MBRTimeTraceExperiment, v1_trace.MBRTimeTraceExperiment)
    d = x.data
    assert d["avgi"].shape == (2, 4) and list(d["ypts"]) == [0, 3]
    assert np.asarray(d["xpts"]).tolist() == RAMSEY_PHASES
    assert len(d["idata"]) == 8 and d["idata"][0].shape == (REPS * x.cfg.read_num,)
    for k in ("avgq", "amps", "phases"):
        assert np.shape(d[k]) == (2, 4)
    d = x.analyze()
    assert d["complex_return"].shape == (2,) and d["Pe"].shape == (2, 4) and np.all(np.isfinite(d["complex_return"]))
    # the last point: floquet_cycle 3, ramsey_phase [180, 90]
    p = x.prog
    assert isinstance(p, MBRTimeTraceProgram) and p.cfg.expt.floquet_cycle == 3
    v1_phases, _, v1_disorder, _ = v1_scramble(p)
    assert [w.wave["phase"] for w in floquet_pulses(p)] == v1_phases
    pre = names(p, "floquet_spec_pre_")
    assert p.get_pulse_param(pre[0], "phase") == pytest.approx(180.0)
    assert v1_disorder[3] != 0.0
    check_table(p, names(p, "floquet_spec_post_"), post_table(p, p.decoder_encoder_pulses, 90.0 - 3 * 7.5,
                                                              disorder=v1_disorder))
    # v2 records its own Floquet cycle (the assembled analysis reads it): what the program plays
    params = x.derived_params()
    assert params["floquet_cycle_us"] == pytest.approx(p.floquet_cycle_us) and "compiled" in params["source"]


def test_time_trace_disorder_phase_on_the_decoder(pcfg):
    o = (0, 0, 1, 0, 0)          # S2, detuned
    x = acquired(job(MBRTimeTraceExperiment, pcfg,
                     MBRTimeTraceExperiment.job_config(o, o, [4], STORS, detunings=[0.0, 0.25, 0.0, 0.0],
                                                       sync_cycles=1, reps=REPS)))
    p = x.prog
    _, _, v1_disorder, _ = v1_scramble(p)
    check_table(p, names(p, "floquet_spec_post_"),
                post_table(p, p.decoder_encoder_pulses, 90.0, disorder=v1_disorder))


# ---- MBR ortho column ------------------------------------------------------------------------------------------
def test_ortho_column(cfg):
    decoders = [tuple(o) for o in C.fixed_n_occupations(1, 5)[:3]]
    x = acquired(job(MBROrthoColumnExperiment, cfg,
                     MBROrthoColumnExperiment.job_config(decoders[0], decoders, STORS, cycle=2,
                                                         decoder_phases_deg=[1.0, 2.0, 3.0], sync_cycles=2,
                                                         reps=REPS)))
    check_v1_class(MBROrthoColumnExperiment, v1_ortho.MBROrthoColumnExperiment)
    d = x.data
    assert d["avgi"].shape == (3, 4) and np.asarray(d["ypts"]).tolist() == [list(o) for o in decoders]
    d = x.analyze()
    assert d["complex_return"].shape == (3,) and np.all(np.isfinite(d["complex_return"]))
    p = x.prog          # decoder 3, ramsey [180, 90]
    assert isinstance(p, MBROrthoColumnProgram)
    assert p.cfg.expt.spectroscopy_final_occupations == list(decoders[2])
    assert p.decoder_encoder_pulses == p._get_encoder_pulses(list(decoders[2]), STORS)
    assert p.encoder_pulses == p._get_encoder_pulses(list(decoders[0]), STORS)
    check_table(p, names(p, "floquet_spec_post_"), post_table(p, p.decoder_encoder_pulses, 90.0 - 2 * 3.0))
    assert [w.wave["phase"] for w in floquet_pulses(p)] == v1_scramble(p)[0]


# ---- MBR Stark calibration -------------------------------------------------------------------------------------
def test_stark_cal(cfg):
    o = (1, 0, 0, 0, 2)
    x = acquired(job(MBRStarkCalExperiment, cfg, MBRStarkCalExperiment.job_config(o, [0, 1, 2], STORS, sync_cycles=2,
                                                                                    reps=REPS),
                     final_analyzer_phase_per_cycle_deg=5.0))
    check_v1_class(MBRStarkCalExperiment, v1_stark.MBRStarkCalExperiment)
    d = x.data
    assert d["avgi"].shape == (3, 4) and list(d["ypts"]) == [0, 1, 2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = x.analyze()
    assert list(d["physical_cycles"]) == [0, 2, 4] and d["complex_return"].shape == (3,)
    assert "phase_per_cycle" in d and "return_phase" in d
    p = x.prog          # 2 pairs = 4 physical cycles, ramsey [180, 90]
    assert isinstance(p, MBRStarkCalProgram) and p.cfg.expt.n_physical_cycle == 4 and p.cfg.expt.floquet_cycle == 0
    rec = V1Recorder(p, 0.0)
    ledger = [0.0] * 4
    rec._play_closed_floquet_cycle_pairs(2, ledger, STORS, extra_forward=0)
    pulses = floquet_pulses(p)
    assert len(pulses) == 2 * 2 * 4 and [w.wave["phase"] for w in pulses] == v1_set_phases(rec)
    pre = names(p, "entire_cycle_phase_pre_")
    assert p.get_pulse_param(pre[0], "phase") == pytest.approx(180.0)
    # the decoder is the inverse of the encoder; the analyzer is corrected by the physical cycles
    check_table(p, names(p, "entire_cycle_phase_post_"), post_table(p, p.encoder_pulses, 90.0 - 4 * 5.0))
    assert p.encoder_clocks > 0 and p.decoder_start_clocks > p.encoder_clocks


def test_stark_cal_refusals(pcfg):
    o = (0, 0, 0, 0, 1)
    base = C._campaign_expt(campaign(), MBRStarkCalExperiment.job_config(o, [1], STORS, reps=REPS))
    base.update(ramsey_phase=[0.0, 0.0], n_cycle_pair=1)

    def build(**kw):
        e = dict(base, **kw)
        return MBRStarkCalProgram(SOCCFG, C._program_cfg(pcfg, e))

    with pytest.raises(ValueError, match="floquet_hardware_loop"):
        build(floquet_hardware_loop=True)
    with pytest.raises(ValueError, match="zero detuning"):
        build(detunings=[0.0, 0.1, 0.0, 0.0])
    assert len(floquet_pulses(build())) == 2 * 4          # one pair: a forward and an inverse cycle of 4 modes


# ---- storage swap phase matrix ---------------------------------------------------------------------------------
def storage_pulses(prog):
    """The storage swaps: flat_top in three segments, phase written at run time -> [(gen, phase, plateau, start)]."""
    out = floquet_pulses(prog)
    assert len(out) % 3 == 0
    for a, b, c in zip(out[::3], out[1::3], out[2::3]):
        assert a.wave["phase"] == b.wave["phase"] == c.wave["phase"] and a.scheduled == b.scheduled == c.scheduled
        assert b.wave["gain"] == a.wave["gain"] // 2 == c.wave["gain"] // 2
    return [(a.gen, a.wave["phase"], b.wave["length"], a.scheduled, a.wave, a.wave["length"] + b.wave["length"]
             + c.wave["length"]) for a, b, c in zip(out[::3], out[1::3], out[2::3])]


def test_storage_swap_phase_accumulation(cfg):
    e = dict(BASE, stor_A=1, stor_B=2, n_pulse=3, advance_phase=5.0)
    p = StorageSwapPhaseAccumulationProgram(SOCCFG, with_expt(cfg, **e))
    ds = cfg.device.storage._ds_storage
    swaps = storage_pulses(p)
    expect = [(1, 0.5, 0.0)] + [(2, 1.0, ph) for _ in range(3) for ph in (0.0, 180.0)] + [(1, 0.5, 180.0 + 30.0)]
    assert len(swaps) == len(expect)
    for (gen, phase, plateau, _, wave, _), (stor, frac, deg) in zip(swaps, expect):
        f = ds.get_freq(f"M1-S{stor}")
        ch = cfg.hw.soc.dacs.flux_low.ch[0] if f < 1800 else cfg.hw.soc.dacs.flux_high.ch[0]
        assert gen == ch
        assert phase == SOCCFG.deg2reg(deg % 360, gen_ch=ch)
        assert plateau == SOCCFG.us2cycles(ds.get_pi(f"M1-S{stor}") * frac, gen_ch=ch)
        assert wave["freq"] == SOCCFG.freq2reg(f, gen_ch=ch)
        # qick 0.2.450 makes a flat_top's ramp gain even (the plateau plays half of it): an odd DAC gain loses one LSB
        # on the ramps; the plateau is v1's gain // 2
        g = int(ds.get_gain(f"M1-S{stor}"))
        assert wave["gain"] == g - g % 2
    # each pulse 4 ticks after the previous one ends (v1: sync_all(us2cycles(0.01)) = 4 v1 cycles)
    for prev, nxt in zip(swaps, swaps[1:]):
        assert nxt[3] - prev[3] == prev[5] + 4
    # the photon is loaded into M1 before and unloaded after (v1's tables)
    check_table(p, names(p, "storage_phase_pre_"), p.get_prepulse_creator(
        [["qubit", "ge", "pi", 0.0], ["qubit", "ef", "pi", 0.0], ["man", "M1", "pi", 0.0]]).pulse)
    check_table(p, names(p, "storage_phase_post_"), p.get_prepulse_creator(
        [["man", "M1", "pi", 180.0], ["qubit", "ef", "pi", 180.0], ["qubit", "ge", "pi", 180.0]]).pulse)


# ---- sideband Stark-shift calibration: v1's core_pulses executed on the recorder -------------------------------
class StarkRecorder(V1Recorder):
    """V1Recorder plus what v1's sideband-Stark core_pulses use: set_pulse_registers writes the phase register."""

    def __init__(self, prog):
        super().__init__(prog, 0.0)
        self.m1s_pi_fracs = list(prog.m1s_pi_fracs)

    def set_pulse_registers(self, **kw):
        self.prog_list.append(("regwi", 1, self.PHASE_SREG, int(kw["phase"])))


@pytest.mark.parametrize("cls, v1_cls", [
    (ssc.SidebandStarkAmplificationModifiedProgram_old, v1_ssc.SidebandStarkAmplificationModifiedProgram_old),
    (ssc.SidebandStarkAmplificationModifiedProgram_newold, v1_ssc.SidebandStarkAmplificationModifiedProgram_newold),
])
@pytest.mark.parametrize("buffer", [False, True])
def test_sideband_stark_register_variants_match_v1(cfg, cls, v1_cls, buffer):
    e = dict(BASE, stor_A=2, stor_B=3, n_pulse=3, advance_phase=-7.25, include_10cycles_buffer=buffer,
             include_10cycles_buffer_in_pi_half=buffer, scramble_sync_cycles=2)
    p = cls(SOCCFG, with_expt(cfg, **e))
    rec = StarkRecorder(p)
    v1_cls.core_pulses(rec)
    pulses = floquet_pulses(p)
    n_seg = 1 if p.m1s_style[1] == "arb" else 3
    v1 = v1_set_phases(rec)
    assert [w.wave["phase"] for w in pulses][::n_seg] == v1
    half = p.m1s_pi_fracs[1] // 2
    assert len(v1) == 2 * half + 2 * 3
    gens = [w.gen for w in pulses][::n_seg]
    assert gens == [p.m1s_ch[1]] * half + [p.m1s_ch[2]] * 6 + [p.m1s_ch[1]] * half
    freqs = [w.wave["freq"] for w in pulses][::n_seg]
    assert freqs == ([SOCCFG.freq2reg(p.m1s_freq_MHz[1], gen_ch=1)] * half + [SOCCFG.freq2reg(p.m1s_freq_MHz[2], gen_ch=1)]
                     * 6 + [SOCCFG.freq2reg(p.m1s_freq_MHz[1], gen_ch=1)] * half)
    # slots: back to back on the line, or pulse + sync (v1 cycles -> v2 ticks)
    starts = [w.scheduled for w in pulses][::n_seg]
    length = sum(w.wave["length"] for w in pulses[:n_seg])
    slots = np.diff(starts)
    sync = int(SOCCFG.us2cycles((10 if cls is ssc.SidebandStarkAmplificationModifiedProgram_newold else 2)
                                / 430.08))
    if cls is ssc.SidebandStarkAmplificationModifiedProgram_old:
        assert set(slots) == ({length + sync} if buffer else {length})
    else:     # newold: A back to back, B pulse + 10 v1 cycles
        assert set(slots[: half - 1]) == {length} and set(slots[half: half + 5]) == {length + sync}


def test_storage_swap_stark_phase(cfg):
    e = dict(BASE, stor_A=1, stor_B=4, n_pulse=2, advance_phase=12.5, scramble_sync_cycles=2)
    p = ssc.StorageSwapStarkPhaseProgram(SOCCFG, with_expt(cfg, **e))
    ds = cfg.device.storage._ds_storage
    pulses = floquet_pulses(p)
    n_seg = 1 if p.m1s_style[3] == "arb" else 3
    a1, train, a2 = pulses[:3], pulses[3:-3], pulses[-3:]
    assert len(train) == 4 * n_seg
    ch_A = cfg.hw.soc.dacs.flux_low.ch[0] if ds.get_freq("M1-S1") < 1800 else cfg.hw.soc.dacs.flux_high.ch[0]
    for seg in a1 + a2:
        assert seg.gen == ch_A and seg.wave["freq"] == SOCCFG.freq2reg(ds.get_freq("M1-S1"), gen_ch=ch_A)
    assert a1[1].wave["length"] == SOCCFG.us2cycles(ds.get_pi("M1-S1") / 2, gen_ch=ch_A)
    assert {s.wave["phase"] for s in a1} == {0}
    assert {s.wave["phase"] for s in a2} == {SOCCFG.deg2reg(50.0, gen_ch=ch_A)}
    # the B train is v1's fractional train: phases 0, 180, 0, 180 at the Floquet row of S4
    rec = V1Recorder(p, 0.0)
    rec._play_m1s_frac_train(4, 4, [0.0, 0.0], [1, 4], logical_phase_deg=0.0, logical_phase_step_deg=180.0,
                             update_phases=False)
    assert [w.wave["phase"] for w in train][::n_seg] == v1_set_phases(rec) == [0, 2 ** 31] * 2
    assert {w.wave["freq"] for w in train} == {SOCCFG.freq2reg(p.m1s_freq_MHz[3], gen_ch=1)}


class StarkAmplification(QsimExperiment, V1StarkAmpExperiment):
    """How the notebooks run these programs: v1's SidebandStarkAmplificationExperiment analysis, v2 acquire."""


@pytest.mark.parametrize("program", [ssc.SidebandStarkAmplificationModifiedProgram_old,
                                     ssc.StorageSwapStarkPhaseProgram,
                                     ssc.SidebandStarkAmplificationModifiedProgram_newold,
                                     StorageSwapPhaseAccumulationProgram])
def test_calibrations_mock_acquire(pcfg, program):
    x = StarkAmplification.__new__(StarkAmplification)
    x.cfg = with_expt(pcfg, **dict(BASE, stor_A=1, stor_B=2, swept_params=["n_pulse", "advance_phase"],
                                   n_pulses=[0, 2], advance_phases=[-5.0, 0.0, 5.0], prepulse=True, postpulse=True,
                                   init_stor=1, ro_stor=1, active_reset=True, pre_selection_reset=True,
                                   man_reset=False, storage_reset=False, include_10cycles_buffer=True))
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=toy)}
    x._ProgramClass = program
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        d = x.acquire()
    assert d["avgi"].shape == (2, 3) and list(d["xpts"]) == [-5.0, 0.0, 5.0] and list(d["ypts"]) == [0, 2]
    assert x.cfg.read_num == 4 and d["idata"][0].shape == (REPS * 4,)
    x.analyze(fit=False)
    assert d["prod_avgi"].shape == (3,)


# ---- campaign planning on v2 -----------------------------------------------------------------------------------
def test_v1_planning_reexported():
    from experiments.qsim import mbr_campaign as v1
    for n in ("mbr_defaults", "build_campaign", "fixed_n_occupations", "pinned_config_set", "MBRCampaign"):
        assert getattr(C, n) is getattr(v1, n)


@pytest.mark.parametrize("N", [1, 2])
def test_campaign_pads_equalize_the_decoder_start(pcfg, N):
    camp = campaign()
    occupations = [tuple(o) for o in C.fixed_n_occupations(N, len(camp.mode_labels))]
    pads = C.encoder_pads_us(pcfg, SOCCFG, camp, occupations)
    assert min(pads.values()) == 0.0 and len(set(pads.values())) > 1
    assert pads == ramsey_pads(pcfg, SOCCFG, occupations, C._time_trace_expt(camp, occupations[0]),
                               program=MBRTimeTraceProgram)
    final = occupations[0]

    def prog(o, pad):
        e = C._campaign_expt(camp, MBRTimeTraceExperiment.job_config(o, final, [2], STORS,
                                                                     sync_cycles=camp.sync_cycles, reps=1))
        e.update(floquet_cycle=2, ramsey_phase=[0.0, 0.0], encoder_pad_us=pad, check_tproc_timing=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return MBRTimeTraceProgram(SOCCFG, C._program_cfg(pcfg, e))

    starts = {prog(o, pads[o]).decoder_start_clocks for o in occupations}
    assert len(starts) == 1


def test_campaign_floquet_timing(pcfg):
    camp = campaign()
    t = C.floquet_timing(pcfg, SOCCFG, camp)
    o = (0, 0, 0, 0, 1)
    x = acquired(job(MBRTimeTraceExperiment, pcfg, MBRTimeTraceExperiment.job_config(
        o, o, [3], camp.modes, sync_cycles=camp.sync_cycles, reps=REPS)))
    assert t["floquet_cycle_us"] == pytest.approx(x.prog.floquet_cycle_us)
    assert t["floquet_cycle_us"] == pytest.approx(x.derived_params()["floquet_cycle_us"])
    assert t["couplings_MHz"] == pytest.approx([1 / (4 * f * t["floquet_cycle_us"]) for f in t["m1s_pi_fracs"]])
    # v2 slot: pulse + sync rounded to the v2 tick, per mode
    slot = sum(SOCCFG.us2cycles(x.prog._pulse_length_us(s - 1) + camp.sync_cycles / 430.08) for s in camp.modes)
    assert t["floquet_cycle_us"] == pytest.approx(SOCCFG.cycles2us(slot))


def test_campaign_smoke_assembles_with_the_v1_classes(pcfg):
    products = C.smoke(pcfg, SOCCFG, STORS, [[0, 0, 0, 0, 3], [1, 0, 0, 0, 2]], reps=REPS)
    assert sorted(products) == ["ortho_column_q0", "ortho_column_q4", "stark_cal", "time_trace"]
    for name, product in products.items():
        assert len(product.children) == 2
        for child in product.children:
            assert isinstance(child, product.child_class) and type(child).__module__.startswith("mmlab.")
            for k in ("avgi", "avgq", "amps", "phases"):
                assert k in child.data
            assert child.recorded_derived_params()["floquet_cycle_us"] == pytest.approx(
                child.prog.calculate_floquet_cycle_us())


def test_campaign_acquire_jobs_sets_the_pads(pcfg):
    from experiments.qsim.mbr_spectrum import MBRSpectrumExperiment
    camp = campaign()
    occupations = [[0, 1, 0, 0, 0], [0, 0, 0, 1, 0]]
    pads = C.encoder_pads_us(pcfg, SOCCFG, camp, occupations)
    product = MBRSpectrumExperiment(occupations, [0], STORS, sync_cycles=camp.sync_cycles, reps=REPS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = C.acquire_jobs(product, pcfg, SOCCFG, camp, pads=pads)
    assert [c.cfg.expt.encoder_pad_us for c in out.children] == [pads[tuple(o)] for o in occupations]
    assert len({c.prog.decoder_start_clocks for c in out.children}) == 1
