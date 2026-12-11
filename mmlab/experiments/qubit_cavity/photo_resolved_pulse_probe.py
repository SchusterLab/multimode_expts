"""Photon-resolved qubit pulse-probe spectroscopy on tProc v2. v1: experiments/qubit_cavity/photo_resolved_pulse_probe.py
(analyze, display, save_data inherited).

Ported: PulseProbePhotonResolvedProgram, PulseProbePhotonResolvedExperiment.

Sweep: the probe frequency, `start` + `step` * k for k < `expts` (MHz), one hardware loop inside reps (v1 order).
Sequence as v1: [cavity_drive: const pulse on the manipulate line at device.manipulate.f_ge[cavity_name], gain
`cavity_gain`, `cavity_length` us, phase 0], then device.manipulate.cycles_add_to_Q v1 tProc cycles after the end of
everything played so far (v1 sync_all(cycles_add_to_Q), with or without cavity_drive), the qubit probe (const, `length`
us, gain `gain`, phase 0), 50 ns (or, with `wait_qubit`, device.qubit.cycles_add_to_R v1 tProc cycles), readout,
relax_delay.

Deviations from v1:
  * device.manipulate.cycles_add_to_Q is read in every run, as v1. The BF5 config does not have it, so v1 failed with an
    AttributeError; here a ValueError says so. Same for device.qubit.cycles_add_to_R with wait_qubit.
  * v1 never declared the manipulate generator; here every line is declared by the base.
  * v1 acquire() reduced the config lists to the qubit's scalars (expt.qubit); the v2 base indexes the lists itself.
  * v1 is a plain RAveragerProgram; here it is on MMProgramV2 (readout length without v1's +1 cycle).
  * v1's 200-cycle sync after initialize is 200 / 430.08 MHz.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.qubit_cavity.photo_resolved_pulse_probe import PulseProbePhotonResolvedExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.qubit_cavity.small_chi_calibration import cycles_add_to_q_us

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)


class PulseProbePhotonResolvedProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        q = self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=qch, name="probe", style="const",
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(e.gain, qch), length=float(e.length))
        if e.cavity_drive:
            if mch is None:
                self._unmapped("manipulate_in")
            self.add_pulse(ch=mch, name="cavity_drive", style="const",
                           freq=float(cfg.device.manipulate.f_ge[e.cavity_name]), phase=0,
                           gain=self.g(e.cavity_gain, mch), length=float(e.cavity_length))
        self.wait_q_us = cycles_add_to_q_us(cfg)
        self.wait_after_us = 0.05
        if e.wait_qubit:
            c = cfg.device.qubit.get("cycles_add_to_R")
            if c is None:
                raise ValueError("wait_qubit: device.qubit.cycles_add_to_R is not in the config (v1 failed here too)")
            self.wait_after_us = int(c[q] if isinstance(c, (list, tuple)) else c) / HW.V1_TPROC_MHZ
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        if e.cavity_drive:
            self.pulse(ch=self._ch(self.man_ch), name="cavity_drive", t=0)
        self.delay_auto(self.wait_q_us)
        self.pulse(ch=self._ch(self.qubit_chs), name="probe", t=0)
        self.delay_auto(self.wait_after_us)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class PulseProbePhotonResolvedExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        prog = PulseProbePhotonResolvedProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        xpts = e.start + e.step * np.arange(e.expts)
        self.data = dict(xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq))
        return self.data
