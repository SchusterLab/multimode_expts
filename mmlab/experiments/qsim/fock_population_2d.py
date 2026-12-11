"""Population versus Floquet cycles and detuning, on tProc v2. v1: experiments/qsim/fock_population_2d.py.

What is v1's, unchanged: FockPopulation2DExperiment's sweep_axes (swept_params ["floquet_cycle", "detunings"], each
detuningss entry becomes cfg.expt.detunings of one point), analyze (FFT, sine fits, dispersion fits against the
recorded coupling), two_mode_population_frequency and display. v1's class is a base class here; the program is the
v2 FockPopulationProgram, whose Floquet pulses play at the calibrated frequency + cfg.expt.detunings (MHz).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Everything in fock_population.py and floquet_train.py: in particular the Floquet cycle is 1-3% longer on v2, and
  analyze() converts cycles to time with the v2 job's recorded floquet_cycle_us (derived_params), so time_us and the
  fitted frequencies are on the v2 clock. A detuned pulse is declared at freq + detuning MHz and rounded once (v1
  added freq2reg(detuning) to the calibrated register: at most one frequency LSB apart).
* Kept from v1: one program per (cycle, detuning) point (no hardware sweep), as the v1 sweep driver did; analyze()
  overwrites data["xpts"] with the first storage's detuning.
"""
from __future__ import annotations

from experiments.qsim import fock_population_2d as _v1
from mmlab.experiments.qsim.fock_population import FockPopulationExperiment, FockPopulationProgram


class FockPopulation2DExperiment(_v1.FockPopulation2DExperiment, FockPopulationExperiment):
    """v1's (time x detuning sweep, FFT and dispersion analysis) on the v2 population Experiment."""

    default_program = FockPopulationProgram
