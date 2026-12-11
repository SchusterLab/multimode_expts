"""Multiparity analysis Experiment on tProc v2. v1: experiments/qsim/multiparity.py.

v1's module runs no program: MultiparityMixin (shot classification, lane order, the confusion-matrix correction) and
the module functions (herald_keep, multiparity_mean_error, multiparity_calibration_config,
multiparity_calibration_from_file) are pure and re-exported here unchanged. The one class that acquires,
MultiparityQsimExperiment, is v1's analyze and display on the v2 QsimExperiment acquire (one v2 program per point,
raw shots in v1's flat order, so the classification reads the same lanes).

Deviations from v1: those of mmlab/experiments/qsim/qsim_base.py. analyze_multiparity accepts an analyzed v2
calibration Experiment as cfg.expt.multiparity_confusion_matrix too (its isinstance check is against v1's
QsimExperiment, of which the v2 one is a subclass).
"""
from __future__ import annotations

from experiments.qsim import multiparity as _v1
from experiments.qsim.multiparity import (  # noqa: F401  (v1's pure helpers are this module's helpers)
    HERALD_CUT_MODES,
    MultiparityMixin,
    herald_keep,
    multiparity_calibration_config,
    multiparity_calibration_from_file,
    multiparity_mean_error,
)
from mmlab.experiments.qsim.qsim_base import QsimExperiment


class MultiparityQsimExperiment(QsimExperiment, _v1.MultiparityQsimExperiment):
    """v1's multiparity analysis and display with the v2 acquire."""
