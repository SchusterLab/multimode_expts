"""M1 Fock ladder with qubit heralds (or qubit resets) after its steps, on tProc v2. v1:
experiments/qsim/fock_prep_herald.py (the physics question and the data layout are in its docstring).

Ported: FockPrepHeraldProgram (what the AGP notebooks run with prep_herald="end"; also the base of
FockPopulationEnsembleProgram), HeraldedCalibrationProgram, FockPrepHeraldExperiment, HeraldedConfusionMatrixExperiment
(the heralded AGP notebooks' readout calibration). _play_ladder and
HeraldedCalibrationProgram._prepare_occupation are v1's, borrowed unchanged (they call prep_man_fock_state,
_play_gate_list, post_selection_measure and active_reset, which the v2 base provides with v1's arguments). The module
helpers (HERALD_MODES, RESET_PARAMS, ladders, prep_lanes, shot_labels, select, labels_from_h5) are v1's.

FockPrepHeraldProgram runs under the v2 FockPopulationExperiment as in v1 (`program=FockPrepHeraldProgram`).

HeraldedConfusionMatrixExperiment: v1's class is a base class here, so its sweep_axes (occupations [n, 0, ...], n =
0..3), shape_data (xpts = prepared number), analyze (the v1 MultiParityConfusionMatrixExperiment matrix from the kept
shots, plus multiparity_confusion_matrix_shot_counts) and display are v1's. Only acquire is new: v1's checks and
config writes, copied (prepulse False, postpulse True, ro_stor 0, floquet_cycle 0, multiparity_confusion_matrix None;
readout 'multiparity', cond_sec_phase -90, phase_second_pulse 180 and prep_herald 'end' required), then the v2
QsimExperiment sweep (v1 called the v1 QsimExperiment.acquire by name, which builds v1 programs). It does not use a v2
MultiParityConfusionMatrixExperiment: it never called that class's acquire, only its analyze and display.

Deviations from v1: a herald readout is the v2 post_selection_measure (readout, wait for the data, 2 us); a reset is
the v2 active_reset (feedback timing of docs/labdev/port.md: settle 0.10 us, margin 0.10 us). The readout count per
shot is checked against the compiled program's triggers (QsimExperiment).
"""
from __future__ import annotations

from experiments.qsim import fock_prep_herald as _v1
from experiments.qsim.fock_prep_herald import (  # noqa: F401  (v1's helpers are this module's helpers)
    HERALD_MODES,
    RESET_LANE_KINDS,
    RESET_PARAMS,
    labels_from_h5,
    ladders,
    prep_lanes,
    select,
    shot_labels,
)
from experiments.qsim.qsim_base import saved_readout_mode
from mmlab.experiments.qsim.fock_population import FockPopulationProgram
from mmlab.experiments.qsim.qsim_base import QsimExperiment


class FockPrepHeraldProgram(FockPopulationProgram):
    """FockPopulationProgram with heralds (and resets) in the M1 ladders (v1 docstring)."""

    @classmethod
    def readouts_per_shot(cls, cfg):
        return super().readouts_per_shot(cfg) + len(prep_lanes(cfg.expt))

    _play_ladder = _v1.FockPrepHeraldProgram._play_ladder

    def _prepare_occupation(self):
        expt = self.cfg.expt
        prep_lanes(expt)  # checks the mode
        if expt.get("prep_herald", "none") == "none":
            return super()._prepare_occupation()
        for storage, number in zip(expt.swap_stors, expt.occupations[1:]):
            if number == 0:
                continue
            self._play_ladder(int(number), f"population_prep_S{storage}")
            self.man_stor_swap(man_idx=1, stor_idx=storage)
        if expt.occupations[0] > 0:
            self._play_ladder(int(expt.occupations[0]), "population_prep_M1")


class HeraldedCalibrationProgram(FockPrepHeraldProgram):
    """Fock n in M1 (n = 0..3) with exactly one herald readout per shot (v1 docstring)."""

    @classmethod
    def readouts_per_shot(cls, cfg):
        return FockPopulationProgram.readouts_per_shot(cfg) + 1

    _prepare_occupation = _v1.HeraldedCalibrationProgram._prepare_occupation


class FockPrepHeraldExperiment(QsimExperiment, _v1.FockPrepHeraldExperiment):
    """v1's (read mode swept over ro_stors, herald analysis and display) with the v2 acquire."""

    default_program = FockPrepHeraldProgram


class HeraldedConfusionMatrixExperiment(QsimExperiment, _v1.HeraldedConfusionMatrixExperiment):
    """v1's heralded multiparity confusion matrix (one job, Fock 0..3 in M1) with the v2 acquire."""

    default_program = HeraldedCalibrationProgram

    def acquire(self, progress=False, debug=False):
        """v1's checks and settings (copied from v1 HeraldedConfusionMatrixExperiment.acquire), then the v2 sweep."""
        expt = self.cfg.expt
        if saved_readout_mode(expt) != "multiparity":
            raise ValueError("HeraldedConfusionMatrixExperiment requires readout='multiparity'")
        if expt.get("cond_sec_phase", 90) != -90 or expt.get("phase_second_pulse", 180) != 180:
            raise ValueError("HeraldedConfusionMatrixExperiment requires cond_sec_phase=-90 "
                             "and phase_second_pulse=180 for n = b0 + 2*b1")
        if expt.get("prep_herald", "none") != "end":
            raise ValueError("HeraldedConfusionMatrixExperiment requires prep_herald='end'")
        expt.prepulse = False
        expt.postpulse = True
        expt.ro_stor = 0
        expt.floquet_cycle = 0
        expt.multiparity_confusion_matrix = None
        return QsimExperiment.acquire(self, progress=progress, debug=debug)
