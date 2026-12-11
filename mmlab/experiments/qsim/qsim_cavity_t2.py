"""Cavity (manipulate or storage) Ramsey on tProc v2. v1: experiments/qsim/qsim_cavity_t2.py
(QsimCavityT2Experiment: analyze and display inherited).

core_pulses(), on the QsimProgram template: wait `wait` us (snapped to the tProc cycle); then the table
[storage M1-S<ro_stor> pi (if ro_stor > 0), f0-g1 pi, e0-f0 pi, g0-e0 pi/2 at phase 360 * ramsey_freq * wait_snapped]
(custom_pulse prefix 't2_readout_'); sync. The template's prepulse makes the superposition; set postpulse False.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py).
* The wait snaps to the v2 tProc cycle (2.504 ns; v1 2.325 ns), and the Ramsey phase uses the snapped wait, as v1
  used its own snapped wait (us2cycles then cycles2us on its clock). xpts stay the requested waits, as in v1.
* Kept from v1: the storage swap is M1-S<ro_stor> whatever man_mode_no or storage_man_modes say.
"""
from __future__ import annotations

from experiments.qsim.qsim_cavity_t2 import QsimCavityT2Experiment as _V1Experiment
from mmlab.experiments.qsim.qsim_base import QsimExperiment, QsimProgram


class QsimCavityT2Program(QsimProgram):
    def core_pulses(self):
        e = self.cfg.expt
        wait_us = self.cycles2us(self.us2cycles(float(e.wait)))
        self.delay_auto(wait_us)
        pulses = [["storage", f"M1-S{e.ro_stor}", "pi", 0]] if e.ro_stor > 0 else []
        pulses += [
            ["multiphoton", "f0-g1", "pi", 0],
            ["multiphoton", "e0-f0", "pi", 0],
            ["multiphoton", "g0-e0", "hpi", (360 * e.ramsey_freq * wait_us) % 360],
        ]
        self.custom_pulse(self.cfg, self.get_prepulse_creator(pulses).pulse, prefix="t2_readout_")
        self.delay_auto()


class QsimCavityT2Experiment(QsimExperiment, _V1Experiment):
    default_program = QsimCavityT2Program
