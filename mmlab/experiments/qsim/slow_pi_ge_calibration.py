"""Slow qubit ge pulse calibration on tProc v2. v1: experiments/qsim/slow_pi_ge_calibration.py (no Experiment class
in v1: run them with QsimExperiment(program=...), sweeping length_to_sweep or wait_time).

SlowPiGeLengthRabiProgram.core_pulses: one row through custom_pulse (prefix 'slow_ge_rabi'): f_ge, the slow_pi_ge
gain (DAC), length `length_to_sweep` us, phase 0, the qubit line, the slow_pi_ge type and sigma; sync.
SlowPiGeRamseyProgram: initialize refuses a slow_pi_ge type other than flat_top and declares the 4-sigma Gaussian
ramp; core_pulses: flat_top at f_ge, slow_pi_ge gain, plateau hpi_length us, phase 0 (t='auto'); a wait of
wait_time us after all lines are idle; the same pulse at phase (360 * ramsey_freq * wait_time) mod 360; sync.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py). The wait snaps to the v2 tProc
  cycle (2.504 ns; v1 2.325 ns); the Ramsey phase uses the requested wait_time, as v1 did.
* v1's Rabi printed the slow pulse parameters at every compile; v2 does not print.
* v1's Rabi __init__ copied reps and rounds into cfg; the v2 base reads cfg.expt.
* Kept from v1: the Rabi reads cfg.length_to_sweep (the top-level copy of cfg.expt); the Ramsey's ramp is 4 sigma
  (v1 add_gauss length 4 sigma), the same as custom_pulse's flat_top on the qubit line.
"""
from __future__ import annotations

from mmlab.experiments.qsim.qsim_base import QsimProgram


class SlowPiGeLengthRabiProgram(QsimProgram):
    def core_pulses(self):
        cfg = self.cfg
        q = self.qubits[0]
        p = cfg.device.qubit.pulses.slow_pi_ge
        table = [[cfg.device.qubit.f_ge[q]], [p.gain[q]], [cfg.length_to_sweep], [0], [self.qubit_chs[q]],
                 [p.type[q]], [p.sigma[q]]]
        self.custom_pulse(cfg, table, prefix='slow_ge_rabi')
        self.delay_auto()


class SlowPiGeRamseyProgram(QsimProgram):
    def initialize(self):
        super().initialize()
        q = self.qubits[0]
        p = self.cfg.device.qubit.pulses.slow_pi_ge
        if p.type[q] != 'flat_top':
            raise ValueError(f"slow_pi_ge must be flat_top, got {p.type[q]!r}")
        self.slow_pi_ge_gain = p.gain[q]
        self.slow_pi_ge_length = float(self.cfg.expt.hpi_length)            # us (v1: generator cycles)
        self.slow_pi_ge_env = self._gauss_env(self._ch(self.qubit_chs[q]), float(p.sigma[q]), 4)

    def _slow(self, name, phase):
        ch = self._ch(self.qubit_chs[self.qubits[0]])
        self.add_pulse(ch=ch, name=name, style='flat_top', envelope=self.slow_pi_ge_env, freq=self.f_ge_reg[0],
                       phase=phase, gain=self.g(self.slow_pi_ge_gain, ch), length=self.slow_pi_ge_length)
        self.pulse(ch=ch, name=name, t='auto')

    def core_pulses(self):
        e = self.cfg.expt
        second_phase = (360.0 * e.ramsey_freq * e.wait_time) % 360.0
        self._slow('slow_pi_ge_ramsey_1', 0)
        self.delay_auto(float(e.wait_time))
        self._slow('slow_pi_ge_ramsey_2', second_phase)
        self.delay_auto()
