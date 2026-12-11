"""MBR campaign planning on tProc v2. v1: experiments/qsim/mbr_campaign.py.

What is v1's, re-exported unchanged (pure: no program, no clock): the config sets (pinned_config_set, pinned_sets,
config_set, config_set_for_job), mbr_defaults, MBRCampaign, build_campaign, fixed_n_occupations and the smoke grids.
The assembled classes (MBRCalibrationSetExperiment, MBRSpectrumExperiment, MBROrthogonalityExperiment, ...) are v1's
too: their job_overrides() plan the jobs and from_children() assembles acquired jobs, whichever image ran them. Their
v2 entry points (same names, child_class re-pointed to the v2 jobs, so a runner of v2 jobs is accepted) are
mmlab/experiments/qsim/mbr_calibration_set.py, mbr_spectrum.py, mbr_orthogonality.py, mbr_time_trace_set.py,
mbr_ham_tomo.py and mbr_disorder_ensemble.py; acquire_jobs takes either.

What depends on the image, and is v2 here:
  encoder_pads_us(cfg, soccfg, campaign, occupations)   the pads from compiled v2 TimeTrace programs (v1's compiled
                                                         v1 programs on a mock station: v1 tProc cycles)
  floquet_timing(cfg, soccfg, campaign)                 the scheduled Floquet cycle of the campaign's modes and sync
                                                         from a compiled v2 program (prog.calculate_floquet_cycle_us),
                                                         with pi_fracs and couplings in QsimExperiment.derived_params'
                                                         keys. v1 jobs had it from v1 programs, or offline from
                                                         experiments/floquet_timing.py, which knows only v1 clocks.
  job_experiment(...), acquire_jobs(...)                 v1's CharacterizationRunner.run_local for v2 jobs, without a
                                                         station: the cfg plus the campaign defaults plus one job's
                                                         overrides (and relax_delay), then acquire.
  smoke(cfg, soccfg, ...)                               v1's smoke on MockQickSocV2: every MBR product at negligible
                                                         depth, assembled with the v1 classes' from_children.

v1's campaign_runner and mock_station build a v1 MultimodeStation and a CharacterizationRunner; on v2 the station
is mmlab's (labdev jobs: mmlab/jobs.py), so they are not ported here.

Deviations from v1
------------------
* Pads are v2 times (encoder length difference in v2 ticks, 2.504 ns). Pads planned with v1's encoder_pads_us must
  not be used for v2 jobs: the encoder lengths differ (v2 ticks, custom_pulse timing on v2).
* The Floquet cycle of a v2 job is 1-3% longer than v1's for the same dataset and sync
  (mmlab/experiments/qsim/floquet_train.py). Couplings derived as 1 / (4 pi_frac T) change by the same factor.
* smoke and acquire_jobs acquire on the soc given (default MockQickSocV2) directly; v1 went through the runner,
  which also logs and saves. Nothing is saved here.
"""
from __future__ import annotations

from copy import deepcopy

from experiments.qsim import mbr_ortho_column as _v1_ortho_column
from experiments.qsim import mbr_stark_cal as _v1_stark_cal
from experiments.qsim import mbr_time_trace as _v1_time_trace
from experiments.qsim.mbr_campaign import (  # noqa: F401  (re-exported: v1's pure planning)
    SMOKE_CYCLE_PAIRS,
    SMOKE_CYCLES,
    SMOKE_ORTHO_CYCLES,
    MBRCampaign,
    build_campaign,
    config_set,
    config_set_for_job,
    fixed_n_occupations,
    mbr_defaults,
    pinned_config_set,
    pinned_sets,
)
from experiments.qsim.mbr_stark_cal import RAMSEY_PHASES
from mmlab.experiments.qsim import mbr_ramsey as _ramsey
from mmlab.experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment
from mmlab.experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment
from mmlab.experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment, MBRTimeTraceProgram
from slab import AttrDict

# v1 job class -> its v2 port, for assembling v1 products from v2 jobs
V2_CHILD = {
    _v1_time_trace.MBRTimeTraceExperiment: MBRTimeTraceExperiment,
    _v1_ortho_column.MBROrthoColumnExperiment: MBROrthoColumnExperiment,
    _v1_stark_cal.MBRStarkCalExperiment: MBRStarkCalExperiment,
}


def _campaign_expt(campaign, override: dict) -> dict:
    """campaign.defaults updated by one job's overrides (v1 default_preprocessor: deepcopy, update)."""
    e = deepcopy(dict(campaign.defaults if hasattr(campaign, "defaults") else campaign))
    e.update(deepcopy(override))
    return e


def job_experiment(cls, cfg, soccfg, expt: dict, soc=None):
    """-> a v2 job Experiment of class `cls` on `cfg` (mmlab.config) with cfg.expt = `expt`, as v1's runner builds
    it (expt.relax_delay overrides device.readout.relax_delay), ready to acquire on `soc` (default MockQickSocV2)."""
    from mmlab.mock import MockQickSocV2

    x = cls.__new__(cls)
    c = AttrDict(deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")}))
    c.device.storage._ds_storage = cfg.device.storage._ds_storage
    c.device.storage._ds_floquet = cfg.device.storage._ds_floquet
    if "_multiphoton" in cfg:
        c._multiphoton = cfg._multiphoton
    c.expt = AttrDict(deepcopy(dict(expt)))
    if "relax_delay" in c.expt:
        c.device.readout.relax_delay = [c.expt.relax_delay]
    x.cfg = c
    x.soccfg = soccfg
    x.im = {c.aliases.soc: soc if soc is not None else MockQickSocV2(soccfg)}
    return x


def acquire_jobs(product, cfg, soccfg, campaign, soc=None, pads: dict | None = None, progress=False):
    """Acquire every job of an assembled product (its job_overrides()) with the v2 job class, assemble them with
    the product's from_children, and return the assembled product. The product is a v1 class (its v1 child class is
    mapped through V2_CHILD) or a v2 entry point (mmlab/experiments/qsim/mbr_spectrum.py etc.: child_class is v2).
    `pads` ({initial occupation: us}, from encoder_pads_us) set each job's encoder_pad_us, as the v1 notebooks do."""
    child_cls = V2_CHILD.get(product.child_class, product.child_class)    # a v2 product names its v2 job class
    children = []
    for override in product.job_overrides():
        override = dict(override)
        if pads is not None:
            override["encoder_pad_us"] = float(pads[tuple(int(n) for n in override["spectroscopy_occupations"])])
        x = job_experiment(child_cls, cfg, soccfg, _campaign_expt(campaign, override), soc=soc)
        x.acquire(progress=progress)
        children.append(x)
    kw = {}
    if getattr(product, "calibration", None) is not None:
        kw["calibration"] = product.calibration
    assembled = type(product).from_children(children, **kw)
    return assembled


def _program_cfg(cfg, expt: dict):
    c = AttrDict(deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")}))
    c.device.storage._ds_storage = cfg.device.storage._ds_storage
    c.device.storage._ds_floquet = cfg.device.storage._ds_floquet
    if "_multiphoton" in cfg:
        c._multiphoton = cfg._multiphoton
    c.expt = AttrDict(dict(qubits=[0], reps=1, rounds=1, **{k: v for k, v in expt.items()
                                                             if k not in ("qubits", "reps", "rounds")}))
    return c


def _time_trace_expt(campaign, occupation) -> dict:
    """The zero-cycle diagonal TimeTrace job of v1's encoder_pads_us, at one point (the first Ramsey phase)."""
    occupation = [int(n) for n in occupation]
    e = _campaign_expt(campaign, MBRTimeTraceExperiment.job_config(
        occupation, occupation, [0], campaign.modes, sync_cycles=campaign.sync_cycles, reps=1))
    e.update(floquet_cycle=0, ramsey_phase=list(RAMSEY_PHASES[0]))
    return e


def encoder_pads_us(cfg, soccfg, campaign, occupations) -> dict:
    """-> {occupation: encoder_pad_us} that gives every encoder the length of the longest, from compiled v2
    programs (v1 encoder_pads_us: same plan, v1 programs). Compiles one zero-cycle diagonal TimeTrace per occupation
    (no hardware). Pass the pad of each job's initial occupation as its encoder_pad_us."""
    occupations = [tuple(int(n) for n in o) for o in occupations]
    expt = _time_trace_expt(campaign, occupations[0])
    return _ramsey.encoder_pads_us(cfg, soccfg, occupations, expt, program=MBRTimeTraceProgram)


def floquet_timing(cfg, soccfg, campaign, occupation=None) -> dict:
    """-> the Floquet timing a v2 job of this campaign plays, in QsimExperiment.derived_params' keys:
    floquet_cycle_us (the scheduled cycle of campaign.modes at campaign.sync_cycles, v2 clocks), m1s_pi_fracs (all
    seven rows), couplings_MHz = 1 / (4 pi_frac T), source. From one compiled zero-pad TimeTrace program."""
    occupation = occupation or [0] * len(campaign.modes) + [1]
    expt = _time_trace_expt(campaign, occupation)
    expt.update(check_tproc_timing=False)
    prog = MBRTimeTraceProgram(soccfg, _program_cfg(cfg, expt))
    cycle_us = float(prog.calculate_floquet_cycle_us([int(s) for s in campaign.modes]))
    pi_fracs = [int(f) for f in prog.m1s_pi_fracs]
    out = dict(floquet_cycle_us=cycle_us, m1s_pi_fracs=pi_fracs, source=f"compiled {type(prog).__name__} (tProc v2)")
    if cycle_us > 0 and all(f > 0 for f in pi_fracs):
        out["couplings_MHz"] = [1.0 / (4.0 * f * cycle_us) for f in pi_fracs]
    return out


def smoke(cfg=None, soccfg=None, swap_stors=(1, 2, 3, 4), occupations=None, reps=10, sync_cycles=1, soc=None):
    """v1 smoke on tProc v2: acquire every MBR product at negligible depth on MockQickSocV2 (default) and assemble
    it. -> {name: assembled}, names stark_cal, time_trace, ortho_column_q{q} (as v1)."""
    from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
    from experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment
    from experiments.qsim.mbr_spectrum import MBRSpectrumExperiment

    if cfg is None:
        from mmlab import config
        cfg = config.pinned()
    if soccfg is None:
        import json

        from qick import QickConfig

        from mmlab import hw
        soccfg = QickConfig(json.loads(hw.V2_SNAPSHOT.read_text()))
    swap_stors = [int(s) for s in swap_stors]
    occupations = occupations or [[0, 0, 0, 0, 3], [1, 0, 0, 0, 2]]
    products = {
        "stark_cal": MBRCalibrationSetExperiment(occupations, SMOKE_CYCLE_PAIRS, swap_stors, sync_cycles=sync_cycles,
                                                 reps=reps),
        "time_trace": MBRSpectrumExperiment(occupations, SMOKE_CYCLES, swap_stors, sync_cycles=sync_cycles, reps=reps),
    }
    for cycle in SMOKE_ORTHO_CYCLES:
        products[f"ortho_column_q{cycle}"] = MBROrthogonalityExperiment(occupations, swap_stors, cycle=cycle,
                                                                        sync_cycles=sync_cycles, reps=reps)
    defaults = mbr_defaults(swap_stors, reps=reps)
    return {name: acquire_jobs(p, cfg, soccfg, defaults, soc=soc) for name, p in products.items()}
