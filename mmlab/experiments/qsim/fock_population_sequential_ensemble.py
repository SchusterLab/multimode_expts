"""Heralded preparation + sequential readout, plain and with the disorder ensemble, on tProc v2. v1:
experiments/qsim/fock_population_sequential_ensemble.py (design in its docstring and docs/status/measurement.md).

The same class tree as v1, each concrete class on one v2 Program or Experiment parent, the readout mixin without a
Program parent:
  HeraldedSequentialMultiparityProgramMixin   the v2 SequentialMultiparityProgramMixin (fock_population_sequential.py)
                                              with v1's heralded lane count
  FockPopulationSequentialHeraldProgram       mixin + v2 FockPrepHeraldProgram (the walk check, no table)
  FockPopulationSequentialEnsembleProgram     mixin + v2 FockPopulationEnsembleProgram (data-memory table)
  FockPopulationSequentialHeraldExperiment    v1's (heralded readout_layout) on the v2 sequential Experiment
  FockPopulationSequentialEnsembleExperiment  v1's (acquire: reps = table rows; shape_data: table, realization indices,
                                              cycle time, per-shot labels and herald_keep; analyze) on the above

What is v1's, unchanged: heralded_readout_layout (prep heralds inserted before the science pairs, herald lanes added
to the preselection lanes), and every Experiment method (v1's classes are base classes). Only the Program classes are
re-composed on the v2 programs; they add no pulses of their own.

Per shot (heralded): [active reset] -> the M1 ladders with their heralds (FockPrepHeraldProgram) -> Floquet train
(software/hardware loop, or the ensemble's table loop: shot k plays row k) -> the template's postpulse (ro_stors[0]
-> M1) -> for each mode of ro_stors: [M1-S<mode> pi swap, 0.2 us], two-bit readout (fock_population_sequential.py).

Data registers (tProc v2: 16). The v2 sequential readout keeps the bit-0 read and the bit-1 phase in two data
registers, and the Floquet hardware loop counts on three non-Floquet registers besides reps (scratch, qsim_read, its
counter; floquet_train.py). With the ensemble (4 storages: 4 frequency + 4 phase + 4 step registers) the
sequential readout's own two registers ("seq_read", "seq_phase") made 17, which does not compile. The heralded classes
here read into "qsim_read" (unused: the template's multi_parity_readout is replaced) and keep the phase in
"floquet_count" (the loop counter, not used after the train). The readout starts after the train, so the two uses
never overlap; pulses and branches are those of fock_population_sequential.py. The plain
FockPopulationSequentialReadoutProgram keeps its own registers; without the table they fit (hardware loop: 12 data
registers with 4 storages, 16 with 6).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Everything in fock_population_sequential.py (feedback timing of the bit readouts, the run-time second phase),
  fock_prep_herald.py (herald readout = readout, wait for data, 2 us), fock_population_ensemble.py (table in data
  memory, v2 frequency words saved as disorder_frequency_words) and floquet_train.py (cycle 1-3% longer).
* Kept from v1: FockPopulationSequentialEnsembleExperiment.shape_data stores the per-shot labels of every shot,
  including rejected ones (herald_keep tells which), and decodes them with the herald lanes of heralded_readout_layout.
"""
from __future__ import annotations

from experiments.qsim import fock_population_sequential_ensemble as _v1
from experiments.qsim.fock_population_sequential_ensemble import heralded_readout_layout  # noqa: F401  (v1's)
from mmlab.experiments.qsim.fock_population_ensemble import FockPopulationEnsembleProgram
from mmlab.experiments.qsim.fock_population_sequential import (
    FockPopulationSequentialReadoutExperiment,
    SequentialMultiparityProgramMixin,
)
from mmlab.experiments.qsim.fock_prep_herald import FockPrepHeraldProgram


class HeraldedSequentialMultiparityProgramMixin(SequentialMultiparityProgramMixin):
    """The v2 sequential hooks with the herald lanes counted (v1); no Program parent. The bit readouts keep their
    values in the two data registers the Floquet register budget already sets aside (module docstring)."""

    READ_REG = "qsim_read"        # the template's multiparity read register (not used: multi_parity_readout is ours)
    PHASE_REG = "floquet_count"   # the Floquet loop counter, dead once the train has ended

    @classmethod
    def readouts_per_shot(cls, cfg):
        return heralded_readout_layout(cfg)["read_num"]


class FockPopulationSequentialHeraldProgram(HeraldedSequentialMultiparityProgramMixin, FockPrepHeraldProgram):
    """Heralded preparation, Floquet train, sequential readout."""


class FockPopulationSequentialEnsembleProgram(HeraldedSequentialMultiparityProgramMixin,
                                              FockPopulationEnsembleProgram):
    """Heralded preparation, one disorder realization per shot, sequential readout."""


class FockPopulationSequentialHeraldExperiment(_v1.FockPopulationSequentialHeraldExperiment,
                                               FockPopulationSequentialReadoutExperiment):
    """v1's preparation-aware sequential decoder on the v2 sequential Experiment."""

    default_program = FockPopulationSequentialHeraldProgram


class FockPopulationSequentialEnsembleExperiment(_v1.FockPopulationSequentialEnsembleExperiment,
                                                 FockPopulationSequentialHeraldExperiment):
    """v1's ensemble acquisition and labels on the v2 heralded sequential Experiment."""

    default_program = FockPopulationSequentialEnsembleProgram
