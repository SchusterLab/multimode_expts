"""M1 Fock ladder with qubit heralds (or qubit resets) after its steps, on tProc v2. v1:
experiments/qsim/fock_prep_herald.py (the physics question and the data layout are in its docstring).

Ported: FockPrepHeraldProgram (what the AGP notebooks run with prep_herald="end"; also the base of
FockPopulationEnsembleProgram), HeraldedCalibrationProgram, FockPrepHeraldExperiment. _play_ladder and
HeraldedCalibrationProgram._prepare_occupation are v1's, borrowed unchanged (they call prep_man_fock_state,
_play_gate_list, post_selection_measure and active_reset, which the v2 base provides with v1's arguments). The module
helpers (HERALD_MODES, RESET_PARAMS, ladders, prep_lanes, shot_labels, select, labels_from_h5) are v1's.

Not ported: HeraldedConfusionMatrixExperiment (its v1 parent, MultiParityConfusionMatrixExperiment, has its own
acquire, which builds v1 programs). FockPrepHeraldProgram runs under the v2 FockPopulationExperiment as in v1
(`program=FockPrepHeraldProgram`).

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
