"""Ports for the heralded AGP measurements (mmlab/experiments/qsim/): HeraldedConfusionMatrixExperiment, the sequential
confusion matrices, the heralded sequential population and disorder-ensemble jobs, fock_population_2d, dark_mode_t1
and the v2 entry points of the AGP assembly (agp_ensemble, agp_sequential_ensemble). Compile on the pinned config,
acquire on MockQickSocV2, compare the played pulses with v1's intent and the data with the shapes v1's analysis reads;
then the heralded sequential ensemble flow of measurement_notebooks/jonginn/agp_sequential_ensemble_measurement.py
(calibration, walk, ensemble jobs through a stand-in runner, W assembly and scan, reload from the manifest)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from experiments.qsim import agp_ensemble as v1_agp_ensemble
from experiments.qsim import agp_sequential_ensemble as v1_agp_seq
from experiments.qsim import dark_mode_encoding as v1_dark
from experiments.qsim import dark_mode_t1 as v1_dark_t1
from experiments.qsim import floquet_train as v1_floquet
from experiments.qsim import fock_population_2d as v1_2d
from experiments.qsim import fock_prep_herald as v1_herald
from experiments.qsim import multiparity_confusion_matrix_sequential as v1_mcms
from mmlab import config
from mmlab import floquet_timing as FT
from mmlab.experiments.qsim import agp_ensemble, agp_sequential_ensemble
from mmlab.experiments.qsim.dark_mode_t1 import DarkT1Experiment, DarkT1Program
from mmlab.experiments.qsim.fock_population_2d import FockPopulation2DExperiment
from mmlab.experiments.qsim.fock_population_ensemble import FockPopulationEnsembleExperiment
from mmlab.experiments.qsim.fock_population_sequential import FockPopulationSequentialReadoutProgram
from mmlab.experiments.qsim.fock_population_sequential_ensemble import (
    FockPopulationSequentialEnsembleExperiment,
    FockPopulationSequentialEnsembleProgram,
    FockPopulationSequentialHeraldExperiment,
    FockPopulationSequentialHeraldProgram,
)
from mmlab.experiments.qsim.fock_prep_herald import HeraldedCalibrationProgram, HeraldedConfusionMatrixExperiment
from mmlab.experiments.qsim.multiparity_confusion_matrix_sequential import (
    HeraldedMultiParityConfusionMatrixSequentialExperiment,
    HeraldedSequentialCalibrationProgram,
    MultiParityConfusionMatrixSequentialExperiment,
)
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt
from tests.labdev.test_port_floquet import floquet_pulses
from tests.labdev.test_port_fock import DARK, HIGH, LOW, POPULATION, REPS, assert_floquet_matches_v1, build, v1_recorder
from tests.labdev.test_port_qsim import check_table, with_prefix

STORS = [2, 3, 5, 7]                   # measurement_notebooks/jonginn/agp_sequential_ensemble_measurement.py
SEQ = dict(POPULATION, prep_herald="end", ro_stors=[0, *STORS], swept_params=["floquet_cycle"],
           multiparity_confusion_matrix=None, multiparity_confusion_matrices=None)
SMALL = dict(SEQ, swap_stors=[2, 3], storage_reset=[2, 3], detunings=[0.0, 0.0], occupations=[1, 0, 0],
             ro_stors=[0, 2, 3])


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


@pytest.fixture(autouse=True)
def no_v1_firmware_check(monkeypatch):
    """v1's per-train timing warning reads the v1 firmware source, which is not installed here."""
    monkeypatch.setattr(v1_floquet, "warn_if_tproc_falls_behind_floquet_train", lambda *a, **k: None)


def toy(x, herald_e_fraction=None):
    """Mock data that reads the prepared occupation back: every prep/reset readout g; for each mode of ro_stors (or
    ro_stor without ro_stors), bit 0 = n & 1, bit 1 = n & 2 of that mode's occupation, as the current point's
    cfg.expt says. herald_e_fraction(expt) -> the fraction of shots whose readout before the science lanes reads e."""
    def respond(n, reads):
        e = x.cfg.expt
        modes = [0, *e.swap_stors]
        ro = list(e.ro_stors) if "ro_stors" in e else [int(e.get("ro_stor", 0))]
        if e.get("readout") != "multiparity":
            ro = []
        lanes = [LOW] * (reads[0] - 2 * len(ro))
        for m in ro:
            k = int(e.get("occupations", [0] * len(modes))[modes.index(m)]) % 4
            lanes += [HIGH if k & 1 else LOW, HIGH if k & 2 else LOW]
        a = np.tile(np.asarray(lanes, dtype=np.int64), (n, 1))
        if herald_e_fraction is not None:
            a[: int(round(n * herald_e_fraction(e))), reads[0] - 2 * len(ro) - 1] = HIGH
        a = a.reshape(-1)
        return [np.stack([a, np.zeros_like(a)], axis=-1)]
    return respond


def experiment(cls, c, herald_e_fraction=None, **expt):
    x = cls.__new__(cls)
    reps, rounds = expt.pop("reps", REPS), expt.pop("rounds", 1)
    x.cfg = with_expt(c, **expt)
    x.cfg.expt.reps, x.cfg.expt.rounds = reps, rounds
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=toy(x, herald_e_fraction))}
    return x


def acquire(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return x.acquire()


def outputs(prog):
    """[gen] of the pulses of one shot in scheduled order (a readout is a pulse on the readout generator)."""
    out = sorted(FT.simulate(prog, 1).outputs, key=lambda o: o.scheduled)
    return [o.gen for o in out if o.kind == "wport"]


# ---- HeraldedConfusionMatrixExperiment ----------------------------------------------------------------------------
def test_heralded_confusion_matrix_mock_acquire(cfg):
    """v1's checks and settings, then Fock 0..3 in M1 with one herald each: the matrix from the kept shots and the
    kept shots per row. Here the herald reads e in half of the Fock-2 shots."""
    x = experiment(HeraldedConfusionMatrixExperiment, cfg, herald_e_fraction=lambda e: 0.5 * (e.occupations[0] == 2),
                   **dict(POPULATION, prep_herald="end", prepulse=True, ro_stor=3, floquet_cycle=7,
                          multiparity_confusion_matrix=np.eye(4).tolist()))
    d = acquire(x)
    e = x.cfg.expt
    assert (e.prepulse, e.postpulse, e.ro_stor, e.floquet_cycle, e.multiparity_confusion_matrix) == (
        False, True, 0, 0, None)
    assert type(x.prog) is HeraldedCalibrationProgram
    assert x.cfg.read_num == 2 + 1 + 2                       # ge and ef reset, the herald, two parities
    assert list(d["xpts"]) == [0, 1, 2, 3] and len(d["idata"]) == 4 and d["idata"][0].shape == (REPS * 5,)
    x.analyze()
    assert np.allclose(x.data["multiparity_confusion_matrix"], np.eye(4))
    assert list(x.data["multiparity_confusion_matrix_shot_counts"]) == [REPS, REPS, REPS // 2, REPS]
    assert HeraldedConfusionMatrixExperiment.analyze is v1_herald.HeraldedConfusionMatrixExperiment.analyze
    for bad, match in ((dict(prep_herald="none"), "prep_herald"), (dict(readout="parity"), "multiparity"),
                       (dict(cond_sec_phase=90), "cond_sec_phase")):
        with pytest.raises(ValueError, match=match):
            acquire(experiment(HeraldedConfusionMatrixExperiment, cfg, **{**POPULATION, "prep_herald": "end", **bad}))


def test_heralded_calibration_sequence(cfg):
    """Fock 0: a bare herald readout; Fock 2: the population ladder (v1's table) and its herald after it. Both before
    the two parity readouts, with the same readouts per shot. (No storage dumps in the reset here, so that only the
    ladder plays between the reset readouts and the herald.)"""
    qch = cfg.hw.soc.dacs.qubit.ch[0]
    for n in (0, 2):
        p = build(HeraldedCalibrationProgram, cfg, **dict(POPULATION, occupations=[n, 0, 0, 0, 0], prep_herald="end",
                                                           floquet_cycle=0, storage_reset=False))
        names = []
        for i in range(n):
            step = with_prefix(p, f"population_prep_M1_step{i}_")
            check_table(p, step, p.get_prepulse_creator(p.prep_man_fock_state(1, str(n))[3 * i:3 * i + 3]).pulse)
            names += step
        assert len(names) == (0 if n == 0 else len(with_prefix(p, "population_prep_M1_")))
        seq = outputs(p)
        reads = [k for k, gen in enumerate(seq) if gen == p.res_ch]
        assert len(reads) == 5
        # after the second reset readout, before the herald: its conditional ge pi (the model plays branches), then the
        # ladder (Fock 0: nothing)
        between = seq[reads[1] + 1:reads[2]]
        ladder = [p.pulses[nm].gen_chs[0] for nm in names for _ in p.pulses[nm].get_wavenames()]   # flat_top: 3
        assert between == [qch] + ladder
        assert qch in seq[reads[2] + 1:reads[3]]                # the parity Ramsey follows the herald


# ---- sequential confusion matrices -----------------------------------------------------------------------------------
def test_heralded_sequential_confusion_matrices(cfg):
    """Fock 0..3 in each read mode, all modes read in order, one herald in every setting (a bare one for vacuum):
    matrices (4, 4, steps) and counts (4, steps), as the AGP assembly reads them."""
    x = experiment(HeraldedMultiParityConfusionMatrixSequentialExperiment, cfg,
                   **dict(SMALL, background_occupations=[0, 0, 0]))
    d = acquire(x)
    assert type(x.prog) is HeraldedSequentialCalibrationProgram
    assert x.cfg.read_num == 2 + 1 + 6 and x.cfg.expt.floquet_cycles == [0]
    assert d["prepared_occupations"].tolist()[:5] == [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [0, 0, 0]]
    assert np.asarray(d["readout_lane_pairs"]).tolist() == [[3, 4], [5, 6], [7, 8]]
    assert 2 in np.asarray(d["preselection_lanes"]).tolist()
    x.analyze()
    assert np.allclose(x.data["multiparity_confusion_matrices"], np.eye(4)[:, :, None])
    assert np.array_equal(x.data["calibration_shot_counts"], np.full((4, 3), REPS))
    vac = build(HeraldedSequentialCalibrationProgram, cfg, **dict(SMALL, occupations=[0, 0, 0], floquet_cycle=0))
    occ = build(HeraldedSequentialCalibrationProgram, cfg, **dict(SMALL, occupations=[0, 3, 0], floquet_cycle=0))
    assert vac.ro_chs[vac.adc_ch]["trigs"] == occ.ro_chs[occ.adc_ch]["trigs"] == 9
    with pytest.raises(ValueError, match="vacuum background"):
        build(HeraldedSequentialCalibrationProgram, cfg, **dict(SMALL, background_occupations=[0, 1, 0],
                                                                floquet_cycle=0))
    with pytest.raises(ValueError, match="prep_herald"):
        build(HeraldedSequentialCalibrationProgram, cfg, **dict(SMALL, prep_herald="none", floquet_cycle=0))
    plain = experiment(MultiParityConfusionMatrixSequentialExperiment, cfg, **dict(SMALL, prep_herald="none"))
    acquire(plain)
    assert plain.cfg.read_num == 2 + 6
    plain.analyze()
    assert np.allclose(plain.data["multiparity_confusion_matrices"], np.eye(4)[:, :, None])
    assert HeraldedMultiParityConfusionMatrixSequentialExperiment.readout_layout is \
        v1_mcms.HeraldedMultiParityConfusionMatrixSequentialExperiment.readout_layout


# ---- heralded sequential population and ensemble ---------------------------------------------------------------------
def test_sequential_herald_program_plays_the_sequential_pulses(cfg):
    """Without heralds the recomposed program plays exactly the v2 sequential program's outputs (pulses, waveform
    words, times, triggers); the register change (qsim_read, floquet_count) does not change them. With the "end"
    herald, one readout more after each ladder."""
    e = dict(SEQ, occupations=[1, 0, 2, 0, 0], floquet_cycle=3, prep_herald="none")
    a = FT.simulate(build(FockPopulationSequentialHeraldProgram, cfg, **e), 1).outputs
    b = FT.simulate(build(FockPopulationSequentialReadoutProgram, cfg, **e), 1).outputs
    assert [(o.kind, o.gen, o.scheduled, o.wave) for o in a] == [(o.kind, o.gen, o.scheduled, o.wave) for o in b]
    p = build(FockPopulationSequentialHeraldProgram, cfg, **dict(e, prep_herald="end"))
    assert p.ro_chs[p.adc_ch]["trigs"] == FockPopulationSequentialHeraldProgram.readouts_per_shot(p.cfg) == 2 + 2 + 10
    assert "seq_read" not in p.reg_dict and {"qsim_read", "floquet_count"} <= set(p.reg_dict)


def test_sequential_herald_walk_mock_acquire(cfg):
    x = experiment(FockPopulationSequentialHeraldExperiment, cfg,
                   **dict(SMALL, occupations=[3, 0, 1], floquet_cycles=[0, 4]))
    d = acquire(x)
    assert x.cfg.read_num == 2 + 2 + 6 and d["avgi"].shape == (2, 3, 2)      # two ladders, two heralds
    x.analyze()
    assert np.allclose(x.data["n_mean"], [[3, 0, 1]] * 2) and "time_us" in x.data


def ensemble(rows=6, **kw):
    table = (np.arange(rows * 4).reshape(rows, 4) - 7) * 0.003
    return dict(SEQ, swap_stors=STORS, storage_reset=STORS, occupations=[3, 0, 0, 0, 0],
                disorder_detunings_mhz=table.tolist(), floquet_cycle=6, **kw)


def test_sequential_ensemble_program(cfg):
    """The notebook's settings (4 storages, 5 read modes, sync 2, hardware loop): it compiles within the 16 data
    registers (with the sequential readout's own two registers it would need 17), shot k plays row k of the table, and
    the tProc keeps ahead of the long trains in the cost model."""
    p = build(FockPopulationSequentialEnsembleProgram, cfg, **ensemble())
    assert p.reps == 6 and len(p.reg_dict) <= 16 and all(f"floquet_step{k}" in p.reg_dict for k in range(4))
    assert p.ro_chs[p.adc_ch]["trigs"] == 2 + 1 + 10
    pulses = [o for o in FT.played_pulses(p, outer_iterations=2) if o.source == "r_wave"
              and o.gen != cfg.hw.soc.dacs.qubit.ch[0]]
    assert len(pulses) == 2 * 6 * 4
    for shot in range(2):
        freqs = np.array([o.wave["freq"] for o in pulses[shot * 24:(shot + 1) * 24]]).reshape(6, 4)
        assert np.all(freqs % 2 ** 32 == p.disorder_frequency_words[shot])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        long = FockPopulationSequentialEnsembleProgram(SOCCFG, with_expt(cfg, **ensemble(
            rows=500, check_tproc_timing=True) | dict(floquet_cycle=1596)))
    assert long.timeline.feasible


def test_sequential_ensemble_mock_acquire(cfg):
    """Labels keep (time, realization, mode), herald_keep (time, realization), with the rejected shots in place."""
    x = experiment(FockPopulationSequentialEnsembleExperiment, cfg,
                   herald_e_fraction=lambda e: 0.5, **ensemble(floquet_cycles=[0, 4, 8]))
    d = acquire(x)
    assert x.cfg.expt.reps == 6 and x.cfg.read_num == 13
    assert d["readout_labels"].shape == (3, 6, 5) and d["herald_keep"].shape == (3, 6)
    assert d["herald_keep"][:, :3].sum() == 0 and d["herald_keep"][:, 3:].all()
    assert d["shot_realization_indices"].shape == (3, 6)
    assert np.array_equal(d["readout_labels"][0, 0], [3, 0, 0, 0, 0])
    assert np.allclose(d["time_us"], np.array([0, 4, 8]) * x.prog.calculate_floquet_cycle_us())
    x.analyze()
    assert np.array_equal(x.data["shot_counts"], np.full((3, 5), 3))


# ---- fock_population_2d -------------------------------------------------------------------------------------------
def test_population_2d_mock_acquire(cfg):
    """One program per (cycle, detuning); the Floquet pulses play at calibrated + detuning; maps (time, detuning)."""
    detuningss = [[-0.01] * 4, [0.0] * 4, [0.012] * 4]
    x = experiment(FockPopulation2DExperiment, cfg, **dict(POPULATION, occupations=[1, 0, 0, 0, 0],
                                                           detuningss=detuningss, floquet_cycles=[0, 4, 8, 12]))
    acquire(x)
    assert x.cfg.expt.swept_params == ["floquet_cycle", "detunings"]
    p = x.prog                                                         # the last point: 12 cycles at +12 kHz
    pulses = floquet_pulses(p)
    assert len(pulses) == 12 * 4
    for o, s in zip(pulses[:4], STORS):
        assert o.wave["freq"] == SOCCFG.freq2reg(p.m1s_freq_MHz[s - 1] + 0.012, gen_ch=p.m1s_ch[s - 1])
    x.analyze(fit=False)
    assert x.data["population"].shape == (4, 3)
    assert np.allclose(x.data["detuning_MHz"], [-0.01, 0.0, 0.012])
    assert np.allclose(x.data["time_us"], np.array([0, 4, 8, 12]) * x.prog.calculate_floquet_cycle_us())
    assert FockPopulation2DExperiment.analyze is v1_2d.FockPopulation2DExperiment.analyze


# ---- dark_mode_t1 ----------------------------------------------------------------------------------------------------
DARK_T1 = dict(DARK, swap_stors=[4, 5], dark_swap_order=[4, 5], detunings=[0.0, 0.0], floquet_cycle=0)


def test_dark_t1_matches_v1(cfg):
    """Load, wait, wait-phase tracking, read: v1's phases (its core_pulses on the recording stand-in), and the wait
    between the load's last pulse and the read's first."""
    wait = 1.5
    e = dict(DARK_T1, swap_man_dark=True, wait_length=wait, dark_wait_phase_rate_MHz=0.07,
             dark_wait_phase_offset_deg=11.0)
    p = build(DarkT1Program, cfg, **e)
    rec = v1_recorder(p, v1_dark.DarkModeProgram)
    rec.us2cycles = lambda us, **k: 0
    v1_dark_t1.DarkT1Program.core_pulses(rec)
    pulses = assert_floquet_matches_v1(p, rec)
    assert len(pulses) == 2 * (40 + 20)
    gaps = np.diff([o.scheduled for o in pulses])
    assert np.all(np.delete(gaps, 59) == 21 + 2)
    assert abs(gaps[59] - (23 + SOCCFG.us2cycles(wait))) <= 2
    no_tracking = build(DarkT1Program, cfg, **dict(e, track_dark_wait_phase=False))
    assert [o.wave["phase"] for o in floquet_pulses(no_tracking)][60:] != [o.wave["phase"] for o in pulses][60:]


def test_dark_t1_mock_acquire(cfg):
    x = experiment(DarkT1Experiment, cfg, **dict(DARK_T1, swept_params=["wait_length"],
                                                  wait_lengths=[0.0, 1.0, 2.0, 3.0, 4.0]))
    d = acquire(x)
    assert type(x.prog) is DarkT1Program and d["avgi"].shape == (5,) and len(d["idata"]) == 5
    assert floquet_pulses(x.prog) == []                     # without swap_man_dark only the wait
    assert DarkT1Experiment.analyze is v1_dark_t1.DarkT1Experiment.analyze


# ---- AGP assembly: v2 entry points --------------------------------------------------------------------------------
class Runner:
    """Stands in for CharacterizationRunner: builds each job on the mock soc, acquires, analyzes, saves its HDF5."""

    station = None

    def __init__(self, cls, c, defaults, directory, start=0):
        self.ExptClass, self.cfg, self.defaults, self.directory = cls, c, defaults, directory
        self.last_job_ids, self.count = [], start

    def execute(self, overrides, batch_size=1, go_kwargs=None, **kwargs):
        jobs, self.last_job_ids = [], []
        for override in overrides:
            settings = dict(self.defaults, **{k: v for k, v in kwargs.items() if k == "storage_reset"}, **override)
            x = experiment(self.ExptClass, self.cfg, **settings)
            acquire(x)
            x.analyze()
            self.count += 1
            x.fname = str(self.directory / f"JOB-{self.count:05d}.h5")
            x.save_data()
            jobs.append(x)
            self.last_job_ids.append(f"JOB-{self.count:05d}")
        return jobs


def test_v1_assembly_refuses_v2_jobs_v2_entry_accepts(cfg, tmp_path):
    """AssembledExperiment.acquire wants runner.ExptClass to be exactly child_class: the v1 classes refuse the v2 job
    classes, so the v2 modules re-point child_class and keep everything else."""
    for v1_cls, v2_cls, job in (
            (v1_agp_seq.CentralBosonAGPSequentialEnsembleExperiment,
             agp_sequential_ensemble.CentralBosonAGPSequentialEnsembleExperiment,
             FockPopulationSequentialEnsembleExperiment),
            (v1_agp_ensemble.CentralBosonAGPEnsembleExperiment, agp_ensemble.CentralBosonAGPEnsembleExperiment,
             FockPopulationEnsembleExperiment)):
        assert v2_cls.child_class is job and issubclass(v2_cls, v1_cls)
        assert v2_cls.__name__ == v1_cls.__name__
        kw = dict(ro_stors=[0, 2, 3]) if "Sequential" in v1_cls.__name__ else {}
        part = v1_cls(1, 2 if not kw else [0, 2, 3], [2, 3], [0, 4], np.zeros((3, 2)), disorder_khz=0,
                      **(dict(kw, disorder_patterns=np.ones((3, 2))) if kw else {}))
        with pytest.raises(TypeError, match="needs"):
            part.acquire(Runner(job, cfg, {}, tmp_path))
    assert agp_sequential_ensemble.CentralBosonAGPSequentialEnsembleDisorderScan.child_class is \
        agp_sequential_ensemble.CentralBosonAGPSequentialEnsembleExperiment
    assert agp_ensemble.CentralBosonAGPEnsembleDisorderScan.child_class is agp_ensemble.CentralBosonAGPEnsembleExperiment


def test_heralded_sequential_ensemble_flow(cfg, tmp_path):
    """The notebook's order on the mock: sequential calibration (saved HDF5), the zero-detuning walk corrected with
    it, the ensemble jobs of two W through the scan's acquire (each W analyzed and saved), the scan, and the reload of
    everything from the manifest."""
    defaults = dict(SMALL, occupations=[1, 0, 0], floquet_cycles=[0])
    cal = experiment(HeraldedMultiParityConfusionMatrixSequentialExperiment, cfg,
                     **dict(defaults, background_occupations=[0, 0, 0]))
    acquire(cal)
    cal.analyze()
    cal.fname = str(tmp_path / "calibration.h5")
    cal.save_data()

    walk = experiment(FockPopulationSequentialHeraldExperiment, cfg,
                      **dict(defaults, floquet_cycles=[0, 4], multiparity_confusion_matrices=cal.fname))
    acquire(walk)
    walk.analyze()
    assert np.allclose(walk.data["n_mean_corrected"], [[1, 0, 0]] * 2)

    rng = np.random.default_rng(20261116)
    patterns = rng.normal(size=(5, 2))
    patterns -= patterns.mean(axis=1, keepdims=True)
    patterns /= np.sqrt((patterns ** 2).mean(axis=1, keepdims=True))
    Scan = agp_sequential_ensemble.CentralBosonAGPSequentialEnsembleDisorderScan
    scan = Scan.from_patterns(disorder_khz=[0, 20], patterns=patterns, photon_sector_number=2,
                              direction=[0, 2, 3], swap_stors=[2, 3], cycles=[0, 4, 8], calibration=cal.fname,
                              disorder_seed=1)
    # the union of the N = 2 states that contribute to M1 (n_M1 >= 2), S2 or S3 (n_s >= 1): all but none, 6
    assert len(scan.children[0].entries) == 6
    runner = Runner(FockPopulationSequentialEnsembleExperiment, cfg, defaults, tmp_path)
    analysis = dict(bootstrap_samples=4, kerr_mhz=-0.03)
    manifest = scan.acquire(runner, name="mock", directory=tmp_path / "assembled", analyze_kwargs=analysis,
                            storage_reset=[2, 3])
    assert runner.count == 12
    for part in scan.children:
        assert all(type(job) is FockPopulationSequentialEnsembleExperiment for job in part.children)
        assert part.data["readout_labels"].shape == (6, 3, 5, 3)    # (job, time, realization, mode)
        assert np.allclose(part.data["multiparity_confusion_matrices"], np.eye(4)[:, :, None])
    data = scan.data
    assert np.allclose(data["disorder_khz"], [0, 20]) and data["agp_metric"].shape[0] == 2
    assert np.allclose(data["time_us"], np.array([0, 4, 8]) * scan.children[0].children[0].prog.floquet_cycle_us)
    reloaded = Scan.from_manifest(manifest)
    reloaded.analyze(**analysis)
    assert type(reloaded.children[0]) is agp_sequential_ensemble.CentralBosonAGPSequentialEnsembleExperiment
    assert type(reloaded.children[0].children[0]) is FockPopulationSequentialEnsembleExperiment
    assert np.allclose(reloaded.data["agp"], data["agp"], equal_nan=True)


def test_ensemble_agp_flow(cfg, tmp_path):
    """agp_ensemble with v2 FockPopulationEnsembleExperiment jobs (agp_ensemble_measurement.py): direction S2, two W,
    the heralded single-mode readout corrected by the identity."""
    defaults = dict(POPULATION, swap_stors=[2, 3], storage_reset=[2, 3], detunings=[0.0, 0.0],
                    occupations=[1, 0, 0], ro_stor=2, prep_herald="end", swept_params=["floquet_cycle"])
    patterns = np.array([[1.0, -1.0], [-1.0, 1.0], [0.5, -0.5]])
    Scan = agp_ensemble.CentralBosonAGPEnsembleDisorderScan
    scan = Scan.from_patterns(disorder_khz=[0, 10], patterns=patterns, photon_sector_number=2, direction=2,
                              swap_stors=[2, 3], cycles=[0, 4], calibration=np.eye(4).tolist())
    runner = Runner(FockPopulationEnsembleExperiment, cfg, defaults, tmp_path)
    scan.acquire(runner, name="mock", directory=tmp_path / "assembled",
                 analyze_kwargs=dict(bootstrap_samples=4, kerr_mhz=-0.03))
    assert runner.count == 2 * len(scan.children[0].entries)
    assert scan.data["agp"].shape[0] == 2 and np.all(np.isfinite(scan.data["agp"]))
