"""Ports: Fock population (plain, heralded, sequential readout, disorder ensemble), dark-mode load / scramble / read,
Floquet displacement Kerr (mmlab/experiments/qsim/). Compile on the pinned config, acquire on MockQickSocV2, compare
the played pulses with v1's intent: the preparation tables (v1's own table code), the Floquet phases (v1's own
methods run on the recording stand-in of test_port_floquet.py), lengths and frequencies, and the data shapes the
v1 analysis reads."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from experiments.qsim import dark_mode_encoding as v1_dark
from experiments.qsim import dark_mode_scramble as v1_scramble_module
from experiments.qsim import floquet_train as v1_floquet
from experiments.qsim import fock_population as v1_population
from experiments.qsim.notebook_helpers.defaults import ACTIVE_RESET_DEFAULTS
from mmlab import config
from mmlab import floquet_timing as FT
from mmlab.experiments.qsim.dark_mode_scramble import DarkModeScrambleProgram
from mmlab.experiments.qsim.floquet_displacement_kerr import (FloquetDisplacementKerrExperiment,
                                                              FloquetDisplacementKerrProgram)
from mmlab.experiments.qsim.fock_population import (FockPopulationExperiment, FockPopulationProgram,
                                                    FockPopulationSetExperiment)
from mmlab.experiments.qsim.fock_population_ensemble import (FockPopulationEnsembleExperiment,
                                                             FockPopulationEnsembleProgram)
from mmlab.experiments.qsim.fock_population_sequential import (FockPopulationSequentialReadoutExperiment,
                                                               FockPopulationSequentialReadoutProgram)
from mmlab.experiments.qsim.fock_prep_herald import FockPrepHeraldProgram, HeraldedCalibrationProgram
from mmlab.experiments.qsim.qsim_base import QsimExperiment
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt
from tests.labdev.test_port_floquet import V1Recorder, floquet_pulses, v1_set_phases
from tests.labdev.test_port_qsim import check_table, played, with_prefix

REPS = 10
HIGH, LOW = 10 ** 6, -10 ** 6          # raw I far above / below the threshold: e / g
STORS = [2, 3, 5, 7]                   # measurement_notebooks/jonginn/agp_measurement.py
# the population jobs of the AGP notebooks: active reset with M1 and storage dumps (ge and ef resets: two readouts, no
# g herald, as the notebooks set no pre_selection_reset), multiparity readout, sync 2
POPULATION = dict(active_reset=True, man_reset=True, storage_reset=STORS, pre_relax_delay=100, relax_delay=200,
                  postpulse=True, init_fock=False, init_stor=0, ro_stor=0, readout="multiparity", parity_fast=False,
                  cond_sec_phase=-90, phase_second_pulse=180, swap_stors=STORS, update_phases=True,
                  detunings=[0.0] * 4, prepulse=False, occupations=[3, 0, 0, 0, 0], floquet_cycle=4,
                  scramble_sync_cycles=2, floquet_hardware_loop=True, check_tproc_timing=False,
                  **ACTIVE_RESET_DEFAULTS)
SIMPLE = dict(POPULATION, active_reset=False, man_reset=False, storage_reset=False)


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


@pytest.fixture(autouse=True)
def no_v1_firmware_check(monkeypatch):
    """v1's per-train timing warning reads the v1 firmware source, which is not installed here."""
    monkeypatch.setattr(v1_floquet, "warn_if_tproc_falls_behind_floquet_train", lambda *a, **k: None)


def build(cls, c, **expt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return cls(SOCCFG, with_expt(c, **expt))


def experiment(cls, c, respond=None, program=None, **expt):
    x = cls.__new__(cls)
    x.cfg = with_expt(c, **expt)
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=respond)}
    if program is not None:
        x._ProgramClass = program
    return x


def lanes(pattern):
    """Mock data: every shot reads `pattern` (one raw I value per readout of the shot)."""
    def respond(n, reads):
        assert reads == [len(pattern)]
        a = np.tile(np.asarray(pattern, dtype=np.int64), n)
        return [np.stack([a, np.zeros_like(a)], axis=-1)]
    return respond


def v1_recorder(prog, cls):
    """V1Recorder with the v1 methods of `cls` (dark modes) borrowed, and the program's pi fractions."""
    names = [k for k in vars(cls) if callable(vars(cls)[k]) and not k.startswith("__")]
    rec_cls = type("Rec", (V1Recorder,), {k: vars(cls)[k] for k in names})
    rec = rec_cls(prog, prog.calculate_floquet_cycle_us(prog.cfg.expt.swap_stors))
    rec.m1s_pi_fracs = list(prog.m1s_pi_fracs)
    return rec


def assert_floquet_matches_v1(prog, rec):
    """Every Floquet pulse: v1's phase register value, mode (frequency) and gain, in v1's order."""
    pulses = floquet_pulses(prog)
    assert [o.wave["phase"] for o in pulses] == v1_set_phases(rec)
    if not rec.pulse_args:            # v1's hardware loop sets registers instead of calling setup_and_pulse
        return pulses
    assert len(pulses) == len(rec.pulse_args)
    for o, a in zip(pulses, rec.pulse_args):
        assert o.gen == a["ch"]
        assert o.wave["freq"] == SOCCFG.freq2reg(a["freq"], gen_ch=a["ch"])
        assert o.wave["gain"] == a["gain"]
    return pulses


# ---- FockPopulationProgram: preparation, train, postpulse ------------------------------------------------------
@pytest.mark.parametrize("occupations, ro_stor", [([1, 0, 2, 0, 0], 3), ([3, 0, 0, 0, 0], 0), ([0, 1, 0, 0, 2], 7)])
def test_population_sequence(cfg, occupations, ro_stor):
    p = build(FockPopulationProgram, cfg, **dict(SIMPLE, occupations=occupations, ro_stor=ro_stor, floquet_cycle=5,
                                                 floquet_hardware_loop=False))
    names = [n for n, _ in played(p)]
    # v1 order: per loaded storage its M1 ladder, then the M1-S swap; then the M1 ladder; train; postpulse; readout
    expected, order = [], []
    for s, n in zip(STORS, occupations[1:]):
        if n:
            ladder = with_prefix(p, f"population_prep_S{s}_")
            check_table(p, ladder, p.get_prepulse_creator(p.prep_man_fock_state(1, str(n))).pulse)
            swap = with_prefix(p, f"Storage{s}dump")
            check_table(p, swap, p.get_prepulse_creator([["storage", f"M1-S{s}", "pi", 0]]).pulse)
            order += [ladder[0], swap[0]]
            expected.append(s)
        else:
            assert with_prefix(p, f"population_prep_S{s}_") == [] and with_prefix(p, f"Storage{s}dump") == []
    m1 = with_prefix(p, "population_prep_M1_")
    if occupations[0]:
        check_table(p, m1, p.get_prepulse_creator(p.prep_man_fock_state(1, str(occupations[0]))).pulse)
        order.append(m1[0])
    else:
        assert m1 == []
    post = with_prefix(p, "post_")              # multiparity readout: only the storage swap (template, v1)
    if ro_stor:
        check_table(p, post, p.get_prepulse_creator([["storage", f"M1-S{ro_stor}", "pi", 0]]).pulse)
        order.append(post[0])
    else:
        assert post == []
    assert [names.index(n) for n in order] == sorted(names.index(n) for n in order)
    # the train between the preparation and the postpulse, v1's phases from a zero ledger
    rec = v1_recorder(p, v1_population.FockPopulationProgram)
    rec._play_scramble_with_phase_offsets([0.0] * 4, STORS, [0.0] * 4)
    pulses = assert_floquet_matches_v1(p, rec)
    assert len(pulses) == 5 * 4
    outs = FT.played_pulses(p)
    first_train, last_train = pulses[0].scheduled, pulses[-1].scheduled
    prep_end = max(o.scheduled for o in outs if o.source == "wmem" and o.gen in (0, 1, 2, 3) and o.index < pulses[0].index)
    after = min(o.scheduled for o in outs if o.source == "wmem" and o.index > pulses[-1].index)   # post or parity
    assert prep_end < first_train and last_train < after
    assert np.all(np.diff([o.scheduled for o in pulses]) == 21 + 2)      # pulse + sync 2 (v1 tProc cycles -> ticks)


def test_population_defaults_and_refusals(cfg):
    e = dict(SIMPLE)
    for k in ("postpulse", "init_stor", "parity_fast", "cond_sec_phase"):
        e.pop(k)
    p = build(FockPopulationProgram, cfg, **e)
    assert (p.cfg.expt.postpulse, p.cfg.expt.init_stor, p.cfg.expt.cond_sec_phase) == (True, 0, -90)
    for bad, match in ((dict(prepulse=True), "prepulse"), (dict(man_mode_no=2), "M1"),
                       (dict(occupations=[1, 0, 0]), "occupations"), (dict(ro_stor=3, postpulse=False), "postpulse")):
        with pytest.raises(ValueError, match=match):
            build(FockPopulationProgram, cfg, **dict(SIMPLE, **bad))


def test_population_mock_acquire_and_v1_analysis(cfg):
    """Every shot reads (e, g) on the two parity readouts: n mod 4 = 1. With the identity matrix the corrected moments
    equal the raw ones. Shapes as the v1 analysis and FockPopulationSetExperiment read them."""
    x = experiment(FockPopulationExperiment, cfg, respond=lanes([LOW, LOW, HIGH, LOW]),
                   **dict(POPULATION, floquet_cycles=[0, 2, 5], multiparity_confusion_matrix=np.eye(4).tolist()))
    d = x.acquire()
    assert x.cfg.read_num == 4 and list(d["xpts"]) == [0, 2, 5]           # ge and ef reset, two parities
    assert d["avgi"].shape == (3,) and len(d["idata"]) == 3 and d["idata"][0].shape == (REPS * 4,)
    x.analyze()
    for key in ("nmod4_mean", "nmod4_mean_corrected", "nmod4_second_moment", "nmod4_second_moment_corrected",
                "n_err", "n2_err", "shot_counts"):
        assert np.shape(x.data[key]) == (3,), key
    assert np.allclose(x.data["nmod4_mean"], 1) and np.allclose(x.data["nmod4_second_moment_corrected"], 1)
    assert list(x.data["shot_counts"]) == [REPS] * 3
    params = x.derived_params()
    assert params["floquet_cycle_us"] == pytest.approx(x.prog.floquet_cycle_us)
    assert params["floquet_cycle_us"] == pytest.approx(SOCCFG.cycles2us(23 * 4))
    assert FockPopulationSetExperiment.child_class is FockPopulationExperiment
    assert FockPopulationExperiment.analyze is v1_population.FockPopulationExperiment.analyze


# ---- heralds -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode, n_heralds", [("end", 2), ("each", 4), ("each_reset", 12)])
def test_prep_herald_lanes(cfg, mode, n_heralds):
    """Occupations [1, 0, 3, 0, 0]: ladders of 3 (S3) and 1 (M1). 'end' one herald per ladder, 'each' one per step,
    'each_reset' a three-readout qubit reset per step. The compiled triggers match v1's lane count."""
    pattern = [LOW] * (2 + n_heralds) + [HIGH, HIGH]
    x = experiment(FockPopulationExperiment, cfg, respond=lanes(pattern), program=FockPrepHeraldProgram,
                   **dict(POPULATION, occupations=[1, 0, 3, 0, 0], prep_herald=mode, floquet_cycles=[0, 3]))
    x.acquire()
    assert x.cfg.read_num == 2 + n_heralds + 2
    x.analyze()
    assert np.allclose(x.data["nmod4_mean"], 3)
    if mode != "each_reset":
        assert np.allclose(x.data["kept_fraction"], 1.0)


def test_heralded_calibration_program(cfg):
    for n in (0, 2):
        p = build(HeraldedCalibrationProgram, cfg, **dict(POPULATION, occupations=[n, 0, 0, 0, 0], prep_herald="end",
                                                           floquet_cycle=0))
        assert p.ro_chs[p.adc_ch]["trigs"] == HeraldedCalibrationProgram.readouts_per_shot(p.cfg) == 2 + 1 + 2


# ---- sequential readout ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fast", [False, True])
def test_sequential_readout_sequence(cfg, fast):
    p = build(FockPopulationSequentialReadoutProgram, cfg, **dict(SIMPLE, ro_stors=[3, 5, 7], parity_fast=fast,
                                                                  floquet_cycle=2))
    assert p.cfg.expt.ro_stor == 3 and p.ro_chs[p.adc_ch]["trigs"] == 6
    # later modes: the M1-S<mode> pi swap before their readout (v1 _play_gate_list prefix)
    for step, s in ((1, 5), (2, 7)):
        check_table(p, with_prefix(p, f"sequential_readout_swap_{step}_"),
                    p.get_prepulse_creator([["storage", f"M1-S{s}", "pi", 0]]).pulse)
    # bit 0 of each mode: the parity Ramsey table of v1
    man = cfg.device.manipulate
    if fast:
        stark = man.revival_stark_shift[0]
        gates = [["multiphoton", "g0-e0", "hpi", 0], ["wait", man.revival_time_fast[0]],
                 ["multiphoton", "g0-e0", "hpi", (180 + 360 * stark * man.revival_time[0]) % 360]]
    else:
        gates = [["qubit", "ge", "hpi", 0], ["wait", man.revival_time[0]], ["qubit", "ge", "hpi", 180]]
    for step in range(3):
        check_table(p, with_prefix(p, f"multiparity_readout_{step}"), p.get_prepulse_creator(gates).pulse)
    # bit 1: hpi at 0, revival/2, hpi at the run-time phase: 180 (+ Stark of revival/2 when fast) if the bit-0 read is
    # g, else + cond_sec_phase (-90). The model takes data-dependent jumps as not taken: the corrected phase plays.
    qch = cfg.hw.soc.dacs.qubit.ch[0]
    wait = (man.revival_time_fast if fast else man.revival_time)[0] / 2
    phase = (180 + (360 * man.revival_stark_shift[0] * wait if fast else 0)) % 360
    second = [o for o in FT.played_pulses(p) if o.source == "r_wave" and o.gen == qch]
    assert len(second) == 3
    assert {o.wave["phase"] for o in second} == {SOCCFG.deg2reg((phase - 90) % 360, gen_ch=qch)}
    raw_keep = SOCCFG.deg2reg(phase, gen_ch=qch)
    assert p.asm().count(f"#{raw_keep if raw_keep < 2 ** 31 else raw_keep - 2 ** 32}") >= 3
    hpi = FT._wmem(p)[p.wave2idx[p.pulses["hpi_qubit_ge_fast" if fast else "hpi_qubit_ge"].get_wavenames()[0]]]
    outs = [o for o in FT.played_pulses(p) if o.gen == qch]
    for b in second:
        a = outs[outs.index(b) - 1]                       # the qubit pulse before: the hpi at phase 0
        assert a.source == "wmem" and a.wave == hpi
        assert b.scheduled - a.scheduled == SOCCFG.us2cycles(SOCCFG.cycles2us(a.wave["length"], gen_ch=qch) + wait)


def test_sequential_mock_acquire_and_v1_analysis(cfg):
    """Mode labels n mod 4 = 1, 2, 3 (bits (e, g), (g, e), (e, e)): the v1 decoder gives p_mod per step."""
    x = experiment(FockPopulationSequentialReadoutExperiment, cfg,
                   respond=lanes([LOW, LOW, HIGH, LOW, LOW, HIGH, HIGH, HIGH]),
                   **dict(POPULATION, ro_stors=[0, 3, 5], floquet_cycles=[0, 4]))
    d = x.acquire()
    assert x.cfg.read_num == 2 + 6
    assert d["avgi"].shape == (2, 3, 2) and list(d["ro_stors"]) == [0, 3, 5]
    assert np.asarray(d["readout_lane_pairs"]).tolist() == [[2, 3], [4, 5], [6, 7]]
    x.analyze()
    assert x.data["p_mod"].shape == (2, 3, 4)
    assert np.allclose(x.data["n_mean"], [[1, 2, 3]] * 2)
    assert "time_us" in x.data


# ---- disorder ensemble ---------------------------------------------------------------------------------------------
ENSEMBLE_STORS = [1, 2, 4, 5]          # measurement_notebooks/jonginn/agp_ensemble_measurement.py


def ensemble_expt(rows=6, **kw):
    table = (np.arange(rows * 4).reshape(rows, 4) - 7) * 0.003
    e = dict(POPULATION, swap_stors=ENSEMBLE_STORS, storage_reset=ENSEMBLE_STORS, occupations=[3, 0, 0, 0, 0],
             prep_herald="end", disorder_detunings_mhz=table.tolist(), floquet_cycle=6)
    e.update(kw)
    return e


def test_ensemble_table_and_rows_per_shot(cfg):
    p = build(FockPopulationEnsembleProgram, cfg, **ensemble_expt())
    table = np.asarray(p.cfg.expt.disorder_detunings_mhz)
    assert p.reps == 6 and p.cfg.expt.rounds == 1
    # data memory: word 0 the pointer, the table (row by row) from disorder_dmem_address (v1 default 32)
    dmem = np.asarray(p.binprog["dmem"]).view(np.uint32)
    assert dmem[0] == 32 and np.array_equal(dmem[32:].reshape(6, 4), p.disorder_frequency_words)
    for i, row in enumerate(table):
        for k, s in enumerate(ENSEMBLE_STORS):
            ch = p.m1s_ch[s - 1]
            assert p.disorder_frequency_words[i, k] == SOCCFG.freq2reg(p.m1s_freq_MHz[s - 1] + row[k], gen_ch=ch)
    # the frequency word of a zero detuning is the declared pulse's
    calibrated = FT._wmem(p)[p.wave2idx[p.pulses[p._floquet_pulse(p.ensemble_pulse_args[0])].get_wavenames()[0]]]
    assert calibrated["freq"] == SOCCFG.freq2reg(p.m1s_freq_MHz[0], gen_ch=p.m1s_ch[0])
    # shot k plays row k; phases first + k * step (v1's registers); 6 cycles of 4 storages per shot
    pulses = [o for o in FT.played_pulses(p, outer_iterations=3) if o.source == "r_wave"]
    assert len(pulses) == 3 * 6 * 4
    for shot in range(3):
        freqs = np.array([o.wave["freq"] for o in pulses[shot * 24:(shot + 1) * 24]]).reshape(6, 4)
        assert np.all(freqs % 2 ** 32 == p.disorder_frequency_words[shot])
    raw = np.array([o.wave["phase"] for o in pulses[:24]], dtype=np.int64).reshape(6, 4)
    first = [SOCCFG.deg2reg(f, gen_ch=1) for f in p.ensemble_first_phases]
    step = [SOCCFG.deg2reg(s, gen_ch=1) for s in p.ensemble_phase_steps]
    assert np.array_equal(raw, (np.array(first) + np.arange(6)[:, None] * np.array(step)) % 2 ** 32)
    assert len(p.reg_dict) <= 16 and all(f"floquet_step{k}" in p.reg_dict for k in range(4))


def test_ensemble_refusals_as_v1(cfg):
    with pytest.raises(ValueError, match="hardware loop"):
        build(FockPopulationEnsembleProgram, cfg, **ensemble_expt(floquet_hardware_loop=False))
    with pytest.raises(ValueError, match="DMEM"):
        build(FockPopulationEnsembleProgram, cfg, **ensemble_expt(disorder_dmem_address=1))
    with pytest.raises(ValueError, match="table"):
        build(FockPopulationEnsembleProgram, cfg, **ensemble_expt(disorder_detunings_mhz=[[0.0, 0.0]]))


def test_ensemble_mock_acquire_and_v1_shapes(cfg):
    x = experiment(FockPopulationEnsembleExperiment, cfg, respond=lanes([LOW] * 3 + [HIGH, LOW]),
                   **ensemble_expt(floquet_cycles=[0, 4, 8]))
    d = x.acquire()
    assert x.cfg.expt.reps == 6 and x.cfg.read_num == 5
    assert d["disorder_frequency_words"].shape == (6, 4) and d["shot_realization_indices"].shape == (3, 6)
    assert d["readout_labels"].shape == (3, 6) and d["herald_keep"].shape == (3, 6)
    assert np.allclose(d["time_us"], np.array([0, 4, 8]) * x.prog.calculate_floquet_cycle_us())
    x.analyze()
    assert np.allclose(x.data["nmod4_mean"], 1)


# ---- dark modes ------------------------------------------------------------------------------------------------------
DARK = dict(init_stor=0, ro_stor=0, prepulse=True, postpulse=True, init_fock=True, parity_fast=False,
            readout="parity", update_phases=True, scramble_sync_cycles=2, check_tproc_timing=False)


@pytest.mark.parametrize("hardware", [False, True])
@pytest.mark.parametrize("stors, order, large, direct, per_side", [
    ([4, 5], [4, 5], False, False, 40 + 20),
    ([1, 2, 3, 4], [3, 1, 4, 2], True, False, 7 * 40 + 3 * 20),
    ([1, 2, 3, 4, 6], [2, 4, 1, 3], True, True, 2 * 40 + 3 * 20),
])
def test_dark_scramble_matches_v1(cfg, hardware, stors, order, large, direct, per_side):
    expt = dict(DARK, swap_stors=stors, dark_swap_order=order, swap_man_large_dark=large,
                large_dark_direct_sequence=direct, load_man_dark=True, swap_man_dark=True, floquet_cycle=3,
                second_rel_phase=180.0, dark_virtual_ramsey=True, dark_virtual_ramsey_phase_per_cycle_deg=7.0,
                detunings=[0.01 * k for k in range(len(stors))], floquet_hardware_loop=hardware)
    p = build(DarkModeScrambleProgram, cfg, **expt)
    rec = v1_recorder(p, v1_dark.DarkModeProgram)
    for k in ("_prepare_selected_dark_mode", "_read_selected_dark_mode", "core_pulses"):
        setattr(rec, k, getattr(v1_scramble_module.DarkModeScrambleProgram, k).__get__(rec))
    rec.core_pulses()
    pulses = assert_floquet_matches_v1(p, rec)
    assert len(pulses) == 2 * per_side + 3 * len(stors)
    if hardware:
        assert "loopnz" in [ins[0] for ins in rec.prog_list]
        sw = floquet_pulses(build(DarkModeScrambleProgram, cfg, **dict(expt, floquet_hardware_loop=False)))
        assert [(o.gen, o.wave["freq"], o.wave["gain"]) for o in pulses] == \
            [(o.gen, o.wave["freq"], o.wave["gain"]) for o in sw]
    # each fractional train: one mode, back to back (pulse + sync); trains follow each other by the sync gap only
    assert np.all(np.diff([o.scheduled for o in pulses]) == 21 + 2)


def test_dark_read_only_and_exactness(cfg):
    p = build(DarkModeScrambleProgram, cfg, **dict(DARK, swap_stors=[4, 5], dark_swap_order=[5, 4], floquet_cycle=2,
                                                   swap_man_dark=True, detunings=[0.0, 0.0]))
    assert len(floquet_pulses(p)) == 2 * 2 + 40 + 20
    none = build(DarkModeScrambleProgram, cfg, **dict(DARK, swap_stors=[4, 5], dark_swap_order=[5, 4], floquet_cycle=2,
                                                      detunings=[0.0, 0.0]))
    assert len(floquet_pulses(none)) == 4
    with pytest.raises(ValueError, match="integer fractional"):
        p._large_dark_fraction_to_n_frac(4, 1, 2, 41, "odd pi_frac")
    with pytest.raises(ValueError, match="different"):
        build(DarkModeScrambleProgram, cfg, **dict(DARK, swap_stors=[4, 5], dark_swap_order=[4, 4], floquet_cycle=1,
                                                    swap_man_dark=True, detunings=[0.0, 0.0]))


def test_dark_scramble_mock_acquire(cfg):
    """As measurement_notebooks/guan/dark_mode.py: QsimExperiment with DarkModeScrambleProgram, a cycle sweep."""
    x = experiment(QsimExperiment, cfg, program=DarkModeScrambleProgram,
                   **dict(DARK, swap_stors=[4, 5], dark_swap_order=[4, 5], load_man_dark=True, swap_man_dark=True,
                          detunings=[0, 0], swept_params=["floquet_cycle"], floquet_cycles=[0, 5, 10]))
    d = x.acquire()
    assert d["avgi"].shape == (3,) and len(d["idata"]) == 3 and d["idata"][0].shape == (REPS,)
    assert x.derived_params()["floquet_cycle_us"] == pytest.approx(SOCCFG.cycles2us(2 * 23))


# ---- Floquet displacement Kerr ---------------------------------------------------------------------------------------
FDK = dict(init_stor=0, ro_stor=0, prepulse=True, postpulse=True, init_fock=False, parity_fast=False,
           swap_stors=[1, 3], man_mode_no=1, ramsey_freq=0.2, zero_floquet_gain=False, scramble_sync_cycles=2,
           check_tproc_timing=False)


def test_displacement_kerr_sequence(cfg):
    p = build(FloquetDisplacementKerrProgram, cfg, **dict(FDK, displace_gain=1000, n_cycle_pair=3))
    e = p.cfg.expt
    assert (e.prepulse, e.postpulse, e.readout) == (False, False, "slow_pi_ge")
    g2a = cfg.device.manipulate.gain_to_alpha[0]
    assert e.init_alpha == pytest.approx(1000 * g2a)
    assert e.floquet_cycle_us == p.floquet_cycle_us == pytest.approx(SOCCFG.cycles2us(2 * 23))
    # closed pairs: v1's phases (forward, then reversed + 180)
    rec = V1Recorder(p, p.floquet_cycle_us)
    rec._play_closed_floquet_cycle_pairs(3, [0.0, 0.0], [1, 3])
    pulses = assert_floquet_matches_v1(p, rec)
    assert len(pulses) == 3 * 4
    # the two displacements around the train: same gain, the second rotated by the Ramsey frame of 2 n cycles
    disp = [n for n, ch in played(p) if n.startswith("displace")]
    assert len(disp) == 2
    gain = int(abs(e.init_alpha) / g2a)
    for n in disp:
        assert p.get_pulse_param(n, "gain") == pytest.approx(gain / 32766, abs=1e-4)
    t = 2 * 3 * p.floquet_cycle_us
    alpha2 = e.init_alpha * np.exp(-2j * np.pi * 0.2 * t)
    assert p.get_pulse_param(disp[0], "phase") == pytest.approx(270.0)
    assert p.get_pulse_param(disp[1], "phase") == pytest.approx((np.angle(np.conj(alpha2), deg=True) - 90) % 360,
                                                                abs=1e-3)
    outs = FT.played_pulses(p)
    d_idx = [o.index for o in outs if o.source == "wmem" and o.gen == cfg.hw.soc.dacs.manipulate_in.ch[0]
             and o.wave["gain"]]                          # not the phase-reset pulse
    assert d_idx[0] < pulses[0].index and pulses[-1].index < d_idx[1]
    assert with_prefix(p, "slow_pi_ge_readout_")


def test_displacement_kerr_mock_acquire(cfg):
    x = experiment(FloquetDisplacementKerrExperiment, cfg,
                   **dict(FDK, swept_params=["displace_gain", "n_cycle_pair"], displace_gains=[500, 1000],
                          n_cycle_pairs=[0, 1, 4]))
    d = x.acquire()
    assert d["avgi"].shape == (2, 3) and list(d["xpts"]) == [0, 1, 4] and list(d["ypts"]) == [500, 1000]
    assert d["floquet_cycle_us"] == pytest.approx(x.prog.floquet_cycle_us)
    assert x.cfg.expt.floquet_cycle_us == pytest.approx(SOCCFG.cycles2us(2 * 23))


# ---- limits: program memory and timing with the notebook settings ----------------------------------------------------
def test_population_program_memory(cfg):
    """Software loop: about 5000 pulses in a full population shot; the hardware loop does not grow."""
    sw = dict(POPULATION, floquet_hardware_loop=False)
    ok = build(FockPopulationProgram, cfg, **dict(sw, floquet_cycle=1100))
    assert len(ok.binprog["pmem"]) < 16384
    with pytest.raises(RuntimeError, match="words of pmem"):
        build(FockPopulationProgram, cfg, **dict(sw, floquet_cycle=1400))
    hw = build(FockPopulationProgram, cfg, **dict(POPULATION, floquet_cycle=1196))
    assert len(hw.binprog["pmem"]) < 400


def test_dark_program_memory(cfg):
    """Large-support load and read (680 pulses) plus the scramble, software loop."""
    e = dict(DARK, swap_stors=[1, 2, 3, 4], dark_swap_order=[1, 2, 3, 4], swap_man_large_dark=True,
             load_man_dark=True, swap_man_dark=True, detunings=[0.0] * 4)
    assert len(build(DarkModeScrambleProgram, cfg, **dict(e, floquet_cycle=1000)).binprog["pmem"]) < 16384
    with pytest.raises(RuntimeError, match="words of pmem"):
        build(DarkModeScrambleProgram, cfg, **dict(e, floquet_cycle=1300))
    hw = build(DarkModeScrambleProgram, cfg, **dict(e, floquet_cycle=2000, floquet_hardware_loop=True))
    assert len(hw.binprog["pmem"]) < 2000          # one loop per fractional train (20 trains), any cycle count


@pytest.mark.parametrize("program, expt", [
    (FockPopulationProgram, dict(POPULATION, floquet_cycle=1196)),
    (FockPopulationProgram, dict(POPULATION, floquet_cycle=1000, floquet_hardware_loop=False)),
    (FockPrepHeraldProgram, dict(POPULATION, floquet_cycle=400, prep_herald="end")),
    (FockPopulationSequentialReadoutProgram, dict(POPULATION, floquet_cycle=396, ro_stors=[0, 2, 3, 5, 7])),
    (FockPopulationEnsembleProgram, ensemble_expt(rows=500, floquet_cycle=796)),
    (DarkModeScrambleProgram, dict(DARK, swap_stors=[4, 5], dark_swap_order=[4, 5], load_man_dark=True,
                                   swap_man_dark=True, detunings=[0, 0], floquet_cycle=2000,
                                   floquet_hardware_loop=True, scramble_sync_cycles=1)),
])
def test_notebook_settings_keep_ahead(cfg, program, expt):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        p = program(SOCCFG, with_expt(cfg, **dict(expt, check_tproc_timing=True)))
    assert p.timeline.feasible


def test_ensemble_at_sync_1_falls_behind_in_the_model(cfg):
    """5 instructions per pulse (20 ticks) against a 22-tick slot, plus the loop's TIME, TEST and JUMP: behind."""
    with pytest.warns(UserWarning, match="Floquet trains"):
        p = FockPopulationEnsembleProgram(SOCCFG, with_expt(cfg, **ensemble_expt(
            rows=4, floquet_cycle=796, scramble_sync_cycles=1, check_tproc_timing=True)))
    assert not p.timeline.feasible
