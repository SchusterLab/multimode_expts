"""Sideband amplitude Rabi on tProc v2. v1: experiments/qsim/sideband_amp_rabi.py (sweep_axes, analysis inherited).

core_pulses() only, on the QsimProgram template: the Floquet row of init_stor with gain `gain` (DAC units), plateau
`length` (us) and frequency + `detune` (MHz), played once at t='auto' on its line (v1 setup_and_pulse), then 0.1 us.
The Experiment is v1's: it sweeps ['detune', 'gain'] (detune outer) through QsimExperiment.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py (feedback timing, shot order, cycle rounding).
* Kept from v1: the plateau length is set on every row, so gauss and preload_flattop rows (arb pulses) are refused, as
  v1 qick refused `length` on an arb pulse (tests/program_asm_golden.py pins sideband_amp_rabi as raising). Only
  flat_top rows run.
* Kept from v1: there is no sync before the pulse; it plays at t='auto' on its line, after the template's prepulse
  (which ends with a sync).
"""
from __future__ import annotations

from experiments.qsim.sideband_amp_rabi import SidebandAmpRabiExperiment as _V1Experiment
from mmlab.experiments.qsim.qsim_base import QsimExperiment, QsimProgram


class SidebandAmpRabiProgram(QsimProgram):
    def core_pulses(self):
        e = self.cfg.expt
        kw = dict(self.m1s_kwargs[e.init_stor - 1])
        kw.update(gain=e.gain, length=e.length)
        kw["freq"] = kw["freq"] + e.detune
        self.add_m1s_pulse(kw, name="sideband_amp_rabi")
        self.pulse(ch=kw["ch"], name="sideband_amp_rabi", t="auto")
        self.delay_auto(0.1)


class SidebandAmpRabiExperiment(QsimExperiment, _V1Experiment):
    default_program = SidebandAmpRabiProgram
