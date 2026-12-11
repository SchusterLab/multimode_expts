"""Parity readout debugging on tProc v2. v1: experiments/qsim/parity_readout_debugging.py.

core_pulses() only, on the QsimProgram template: sync, the table [qubit ge pi, M1 pi] (custom_pulse prefix 'test_'),
sync. The readout (parity, Wigner, ...) is the template's. As in v1 there is no Experiment class: run it with
mmlab.experiments.qsim.qsim_base.QsimExperiment(program=ParityReadoutDebuggingProgram).

Deviations from v1: those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py).
"""
from __future__ import annotations

from mmlab.experiments.qsim.qsim_base import QsimProgram


class ParityReadoutDebuggingProgram(QsimProgram):
    def core_pulses(self):
        creator = self.get_prepulse_creator([['qubit', 'ge', 'pi', 0], ['man', 'M1', 'pi', 0]])
        self.delay_auto()
        self.custom_pulse(self.cfg, creator.pulse, prefix='test_')
        self.delay_auto()
