"""Floquet gain chevron on tProc v2. v1: experiments/qsim/floquet_gain_chevron.py (analysis, chevron_analysis inherited).

core_pulses() only, on the QsimProgram template: the Floquet row of init_stor at frequency + `detune` (MHz) and gain
`gain` (DAC units), its own waveform and length, played m1s_pi_fracs[init_stor - 1] times, each followed by a wait
of scramble_sync_cycles (default 10) v1 tProc cycles, then a sync. Sweeps through QsimExperiment
(swept_params ['detune', 'gain'] for the 2D chevron fit).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py.
* scramble_sync_cycles is in v1 tProc cycles (430.08 MHz) and becomes delay_auto(n / 430.08 MHz), rounded to the v2
  tProc tick (2.504 ns): 10 -> 23.25 ns in v1, 22.5 ns here (as floquet_train.py).
* v1 wrote the frequency register as freq2reg(dataset freq + detune); v2 declares the pulse at that frequency in MHz.
* Every row type runs (gauss, preload_flattop, flat_top): the length is not overridden.
"""
from __future__ import annotations

from experiments.qsim.floquet_gain_chevron import FloquetGainChevronExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.experiments.qsim.qsim_base import QsimExperiment, QsimProgram


class FloquetGainChevronProgram(QsimProgram):
    def core_pulses(self):
        e = self.cfg.expt
        i = e.init_stor - 1
        kw = dict(self.m1s_kwargs[i])
        kw["freq"] = self.m1s_freq_MHz[i] + e.detune
        kw["gain"] = e.gain
        sync_us = int(e.get("scramble_sync_cycles", 10)) / HW.V1_TPROC_MHZ
        name = self.add_m1s_pulse(kw, name="floquet_gain_chevron")
        for _ in range(self.m1s_pi_fracs[i]):
            self.pulse(ch=kw["ch"], name=name, t="auto")
            self.delay_auto(sync_us)
        self.delay_auto()


class FloquetGainChevronExperiment(QsimExperiment, _V1Experiment):
    default_program = FloquetGainChevronProgram
