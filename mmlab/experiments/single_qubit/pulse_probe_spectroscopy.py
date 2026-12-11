"""Pulse-probe (qubit) spectroscopy on tProc v2. v1: experiments/single_qubit/pulse_probe_spectroscopy.py (analyze and
display inherited).

Ported: PulseProbeSpectroscopyProgram, PulseProbeSpectroscopyExperiment. Not ported: the volt sweep experiment.

Sweep: the probe frequency, `start` + `step` * k for k < `expts` (MHz), as one hardware loop inside reps (v1 order).
Probe: flat_top on the qubit line, Gaussian ramps of `sigma` (4 sigma long), plateau `length` us, gain `gain` (DAC).

Deviation from v1: `active_reset=True` raises. v1's acquire() then failed with a NameError (MM_base and
MMAveragerProgram are not imported there), and its program never played an active reset anyway.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.single_qubit.pulse_probe_spectroscopy import PulseProbeSpectroscopyExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)


class PulseProbeSpectroscopyProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=qch, name="probe", style="flat_top", envelope=self._gauss_env(qch, float(e.sigma), 4),
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(e.gain, qch), length=float(e.length))
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e = cfg.expt
        if e.prepulse:
            pre = self.get_prepulse_creator(e.pre_sweep_pulse).pulse.tolist() if e.gate_based else e.pre_sweep_pulse
            self.custom_pulse(cfg, pre, prefix="pre_")
        self.pulse(ch=self._ch(self.qubit_chs), name="probe", t=0)
        self.measure_wrapper()


class PulseProbeSpectroscopyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        if e.get("active_reset", False):
            raise NotImplementedError("active_reset: v1 failed here (NameError) and its program played no reset")
        prog = PulseProbeSpectroscopyProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]          # readout 0, last read
        xpts = e.start + e.step * np.arange(e.expts)
        self.data = dict(xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq))
        return self.data
