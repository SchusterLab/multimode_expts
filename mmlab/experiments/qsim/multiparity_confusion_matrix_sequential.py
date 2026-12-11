"""Per-step confusion matrices of the sequential multiparity readout, on tProc v2. v1:
experiments/qsim/multiparity_confusion_matrix_sequential.py.

What is v1's, unchanged: validate_heralded_sequential_calibration, and every Experiment method (v1's classes are
base classes): MultiParityConfusionMatrixSequentialExperiment.acquire (clears the matrices, prepulse False,
floquet_cycle(s) 0, swept_params ["occupations"], then the v2 sweep), sweep_axes (Fock 0..3 in each read mode over
the background occupations), shape_data, analyze (matrices (4, 4, steps) and calibration_shot_counts (4, steps)),
display; HeraldedMultiParityConfusionMatrixSequentialExperiment.readout_layout (at least one herald lane).

HeraldedSequentialCalibrationProgram is rewritten (v1's methods call super() of the v1 class, so they cannot be
borrowed) with v1's body: initialize checks the settings first; readouts_per_shot = heralded_readout_layout with one
herald at least; the vacuum setting plays one bare herald readout (post_selection_measure, prefix
"sequential_calibration_vacuum_herald"), the others the heralded preparation. So every setting of the job has the
same readouts.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Everything in fock_population_sequential_ensemble.py, fock_population_sequential.py and fock_prep_herald.py.
* Kept from v1: only n mod 4 is calibrated (4 prepared numbers per step); the later modes' swaps bring their storage
  into M1 while earlier photons stay there (fock_population_sequential.py), so with vacuum background each step reads
  only its own mode.
"""
from __future__ import annotations

from experiments.qsim import multiparity_confusion_matrix_sequential as _v1
from experiments.qsim.multiparity_confusion_matrix_sequential import (  # noqa: F401  (v1's)
    validate_heralded_sequential_calibration,
)
from mmlab.experiments.qsim.fock_population_sequential import (
    FockPopulationSequentialReadoutExperiment,
    FockPopulationSequentialReadoutProgram,
)
from mmlab.experiments.qsim.fock_population_sequential_ensemble import (
    FockPopulationSequentialHeraldProgram,
    heralded_readout_layout,
)


class MultiParityConfusionMatrixSequentialExperiment(_v1.MultiParityConfusionMatrixSequentialExperiment,
                                                     FockPopulationSequentialReadoutExperiment):
    """v1's prepared-occupation sweep on the v2 sequential Experiment."""

    default_program = FockPopulationSequentialReadoutProgram


class HeraldedSequentialCalibrationProgram(FockPopulationSequentialHeraldProgram):
    """The same single herald in vacuum and occupied calibration states (v1)."""

    def initialize(self):
        validate_heralded_sequential_calibration(self.cfg.expt)
        super().initialize()

    @classmethod
    def readouts_per_shot(cls, cfg):
        return heralded_readout_layout(cfg, minimum_prep_heralds=1)["read_num"]

    def _prepare_occupation(self):
        if sum(self.cfg.expt.occupations) == 0:
            self.post_selection_measure(parity=False, prefix="sequential_calibration_vacuum_herald")
        else:
            super()._prepare_occupation()


class HeraldedMultiParityConfusionMatrixSequentialExperiment(
        _v1.HeraldedMultiParityConfusionMatrixSequentialExperiment, MultiParityConfusionMatrixSequentialExperiment):
    """v1's heralded calibration (herald lane layout) on the v2 calibration Experiment."""

    default_program = HeraldedSequentialCalibrationProgram
