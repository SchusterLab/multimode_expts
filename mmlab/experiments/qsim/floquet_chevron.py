"""Floquet chevron on tProc v2. v1: experiments/qsim/floquet_chevron.py (analysis inherited).

core_pulses() only, on the QsimProgram template: the Floquet row of init_stor, detuned by `detune` (MHz) and with the
plateau `length` (us), played m1s_pi_fracs[init_stor - 1] times back to back (each after the previous one ends, as
v1's pulse(ch) + sync_all()), then a sync. Sweeps through QsimExperiment (swept_params, e.g. ['detune', 'length']).

Kept from v1: the plateau length is set for every row, so rows whose Floquet waveform is gauss or preload_flattop
(arb pulses) are refused (v1 qick refused `length` on an arb pulse; tests/test_qsim_notebook_mock_acquisition.py
records that). Only flat_top rows run.
"""
from __future__ import annotations

from experiments.qsim.floquet_chevron import FloquetChevronExperiment as _V1Experiment
from mmlab.experiments.qsim.qsim_base import QsimExperiment, QsimProgram


class FloquetChevronProgram(QsimProgram):
    def core_pulses(self):
        i = self.cfg.expt.init_stor - 1
        kw = dict(self.m1s_kwargs[i])
        kw["freq"] = self.m1s_freq_MHz[i] + self.cfg.expt.detune
        kw["length"] = self.cfg.expt.length
        name = self.add_m1s_pulse(kw, name="floquet_chevron")
        for _ in range(self.m1s_pi_fracs[i]):
            self.pulse(ch=kw["ch"], name=name, t="auto")
            self.delay_auto()
        self.delay_auto()


class FloquetChevronExperiment(QsimExperiment, _V1Experiment):
    default_program = FloquetChevronProgram
