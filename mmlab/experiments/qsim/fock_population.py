"""Definite Fock preparation and population readout on tProc v2. v1: experiments/qsim/fock_population.py.

What is v1's, unchanged: the module helpers (validate_occupations, set_population_defaults,
validate_population_config, mode_name, multiparity_moment_error, calibration_record, recorded_cycle_us, NUMBERS),
FockPopulationProgram._prepare_occupation and core_pulses (borrowed as is: they only call _play_gate_list,
prep_man_fock_state, man_stor_swap and the v2 Floquet train), and FockPopulationExperiment's sweep_axes, analyze,
display and from_h5file (the v1 Experiment is a base class here). FockPopulationSetExperiment is v1's, with the v2
Experiment as its child class.

The program, per shot (QsimProgram template, mmlab/experiments/qsim/qsim_base.py):
  [active reset] -> for each storage with n > 0, in swap_stors order: the M1 Fock-n ladder (prep_man_fock_state,
  "population_prep_S<s>_"), then the M1-S<s> pi swap (man_stor_swap: custom_pulse "Storage<s>dump" + 0.2 us) ->
  the M1 ladder of occupations[0] ("population_prep_M1_") -> floquet_cycle cycles of the Floquet train over
  swap_stors (_play_scramble_with_phase_offsets, ledger from zeros) -> postpulse (ro_stor -> M1) -> readout.
Each ladder is played as v1 _play_gate_list: sync, custom_pulse, sync (v2: delay_auto(), custom_pulse,
delay_auto()). An empty ladder (n = 0) plays nothing.

Limits (pinned config: preload_flattop rows, 21-cycle pulses, pi_frac 40; tests/labdev/test_port_fock.py)
-------------------------------------------------------------------------------------------------------------
* Software Floquet loop (floquet_hardware_loop False): 3 program words per pulse. With the full population shot
  (active reset with M1 and storage dumps, a Fock-3 ladder, multiparity readout) qick compiles up to about 2700
  cycles of 2 modes or 1340 of 4 (about 5400 pulses); beyond that it refuses ("words of pmem", 16384). v1 had twice
  the memory. The AGP notebooks' cycle grids (up to 1196 cycles of 4 modes) need the hardware loop, as they use.
* Hardware loop (FLOQUET_DEFAULTS, used by the AGP notebooks): the program size does not grow with floquet_cycle;
  the largest grid in the notebooks (cycles 0 .. 1196 of 4 modes, measurement_notebooks/jonginn/agp_measurement.py)
  compiles to under 400 words.
* Timing (mmlab/floquet_timing.py cost model): with the notebook settings (4 modes, scramble_sync_cycles 2, either
  loop, active reset with M1 and storage dumps, the "end" herald, Fock 3) the tProc keeps ahead of every Floquet
  pulse; FloquetProgram warns at compile time if a setting does not.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Everything in mmlab/experiments/qsim/floquet_train.py (the Floquet cycle is 1-3% longer on v2; the sync is in v1
  cycles; v2 jobs record the v2 cycle time in derived_params) and qsim_base.py (feedback timing, shot order).
* Kept from v1: initialize() writes the population defaults into cfg.expt (prepulse False, postpulse True, init_stor
  0, ro_stor 0, parity_fast False, cond_sec_phase -90) before the base reads it, and refuses prepulse=True,
  man_mode_no != 1, ro_stor > 0 without postpulse.
* Kept from v1: the swap of a storage load goes through man_stor_swap, whose custom_pulse prefix is
  "Storage<s>dump" (the name of the reset swap) and which waits a fixed 0.2 us after the swap.
* Kept from v1: the Floquet ledger starts at zero after the preparation (the preparation pulses are not Floquet
  pulses and do not advance it), and the disorder phase offsets of the train are computed but not used (the
  postpulse is a plain pi swap at phase 0).
"""
from __future__ import annotations

from copy import deepcopy

from experiments.qsim import fock_population as _v1
from experiments.qsim.fock_population import (  # noqa: F401  (v1's helpers are this module's helpers)
    NUMBERS,
    assembled_from_h5file,
    calibration_record,
    mode_name,
    multiparity_moment_error,
    recorded_cycle_us,
    set_population_defaults,
    validate_occupations,
    validate_population_config,
)
from mmlab.experiments.qsim.floquet_train import FloquetProgram
from mmlab.experiments.qsim.qsim_base import QsimExperiment

_V1 = _v1.FockPopulationProgram


class FockPopulationProgram(FloquetProgram):
    """The qsim template with the population core: prepare ``occupations``, run the Floquet train (v1 docstring)."""

    def initialize(self):
        expt = self.cfg.expt
        set_population_defaults(expt)
        validate_population_config(expt)
        super().initialize()

    def _play_gate_list(self, pulses, prefix):
        """v1: sync_all(); custom_pulse(gate table); sync_all(). Nothing for an empty list."""
        if not pulses:
            return
        creator = self.get_prepulse_creator(deepcopy(pulses))
        self.delay_auto()
        self.custom_pulse(self.cfg, creator.pulse, prefix=prefix)
        self.delay_auto()

    _prepare_occupation = _V1._prepare_occupation
    core_pulses = _V1.core_pulses


class FockPopulationExperiment(QsimExperiment, _v1.FockPopulationExperiment):
    """v1 FockPopulationExperiment (sweep over floquet_cycles, multiparity analysis) with the v2 acquire."""

    default_program = FockPopulationProgram


class FockPopulationSetExperiment(_v1.FockPopulationSetExperiment):
    """v1's assembled set; its jobs are v2 FockPopulationExperiments."""

    child_class = FockPopulationExperiment
