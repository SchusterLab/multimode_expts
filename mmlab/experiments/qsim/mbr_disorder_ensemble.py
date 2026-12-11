"""MBR diagonal-disorder ensemble over v2 spectrum parts. v1: experiments/qsim/mbr_disorder_ensemble.py.

v1's MBRDisorderEnsembleExperiment is built from saved MBRSpectrumExperiment parts (from_parts; acquire raises, as v1).
Here child_class is the v2 MBRSpectrumExperiment (mmlab/experiments/qsim/mbr_spectrum.py), so the parts are v2 ones;
from_manifest loads them with it and the calibration set with the v2 MBRCalibrationSetExperiment.
realization_spectrum (v1 built a v1 MBRSpectrumExperiment by name) returns the v2 one, same settings. The planning
(DiagDisorderConfig, plan_diagonal_disorder), the analysis (analyze, analyze_diagonal_disorder), display and save are
v1's, unchanged, and re-exported.

Deviations from v1: none of its own; the jobs' are in mbr_time_trace.py. Kept from v1: analyze(excluded_occupations=)
re-assembles each part without the excluded jobs with v1's MBRSpectrumExperiment.from_children (analysis only; the
v2 jobs are subclasses of v1's, so it accepts them); the plan's time estimate is v1's (3.76 s per point at 1200 reps).
"""
from __future__ import annotations

import numpy as np

from experiments.qsim import mbr_disorder_ensemble as _v1
from experiments.qsim.mbr_disorder_ensemble import (  # noqa: F401  (v1's planning and analysis)
    DEFAULT_MATRIX_PENCIL,
    DiagDisorderConfig,
    analyze_diagonal_disorder,
    plan_diagonal_disorder,
)
from mmlab.experiments.qsim.mbr_calibration_set import calibration_kwargs
from mmlab.experiments.qsim.mbr_spectrum import MBRSpectrumExperiment


class MBRDisorderEnsembleExperiment(_v1.MBRDisorderEnsembleExperiment):
    """v1's ensemble of spectrum parts; the parts are v2 MBRSpectrumExperiments."""

    child_class = MBRSpectrumExperiment

    @classmethod
    def _from_manifest_kwargs(cls, manifest, path):
        return dict(realizations=manifest["parameters"]["realizations"], **calibration_kwargs(manifest))


def realization_spectrum(plan, record, calibration, campaign, config=None):
    """-> the v2 MBRSpectrumExperiment that acquires one planned realization (v1 docstring: its jobs play the
    realization's detunings, -onsite_MHz, and the calibration set's correction with config.branch_overrides)."""
    config = config or DiagDisorderConfig()
    return MBRSpectrumExperiment(
        record["selected_occupations"], plan.cycles, campaign.modes,
        calibration=calibration, cycle_branches=dict(config.branch_overrides),
        detunings=(-np.asarray(record["onsite_MHz"])).tolist(),
        sync_cycles=campaign.sync_cycles, reps=config.reps,
        realization_record=record,
        notes=f"diagonal disorder r={record['realization']} seed={record['seed']}")
