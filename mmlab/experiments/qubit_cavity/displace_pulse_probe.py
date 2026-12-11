"""Qubit pulse-probe spectroscopy after a cavity displacement, on tProc v2. v1: experiments/qubit_cavity/
displace_pulse_probe.py (analyze and display inherited).

Ported: PulseProbeSpectroscopyProgram, PulseProbeSpectroscopyExperiment (same names as v1; autocal's bare name
'PulseProbeSpectroscopyExperiment' still means the single_qubit/pulse_probe_spectroscopy port, see mmlab.autocal).
Not ported: PulseProbeVoltSweepSpectroscopyExperiment. It sets a DC source handed in by the caller
(`dc_instr.set_voltage(channel=, voltage=)`); the station has no such voltage source, and peripherals must go
through the station.

Sweep: the probe frequency, `start` + `step` * k for k < `expts` (MHz), one hardware loop inside reps (v1 order).
Sequence as v1: [cavity drive on the manipulate line if `cavity_drive`: a Gaussian (`cavity_pulse` = [True, sigma],
4 sigma) or a const pulse of `cavity_length` us, at device.manipulate.f_ge[cavity_name], gain `cavity_gain`, phase 0],
sync, the qubit probe (flat_top, Gaussian ramps of `sigma` us, 4 sigma, plateau `length` us, gain `gain`, phase 0),
then 50 ns (or, with `wait_qubit`, device.qubit.cycles_add_to_R v1 tProc cycles), readout, relax_delay.

Deviations from v1:
  * `wait_qubit` reads device.qubit.cycles_add_to_R, which the BF5 config does not have: v1 then failed with an
    AttributeError; here a ValueError says so. When it is set, it is counted in v1 tProc cycles (430.08 MHz), as v1.
  * v1 never declared the manipulate generator; here every line is declared by the base.
  * v1 acquire() reduced the config lists to the qubit's scalars (expt.qubit); the v2 base indexes the lists itself.
  * v1 is a plain RAveragerProgram; here it is on MMProgramV2 (readout length without v1's +1 cycle).
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.qubit_cavity.displace_pulse_probe import PulseProbeSpectroscopyExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)


class PulseProbeSpectroscopyProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=qch, name="probe", style="flat_top", envelope=self._gauss_env(qch, float(e.sigma), 4),
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(e.gain, qch), length=float(e.length))
        if e.cavity_drive:
            f_cav = float(cfg.device.manipulate.f_ge[e.cavity_name])
            common = dict(ch=mch, name="cavity_drive", freq=f_cav, phase=0, gain=self.g(e.cavity_gain, mch))
            if e.cavity_pulse[0]:
                self.add_pulse(style="arb", envelope=self._gauss_env(mch, float(e.cavity_pulse[1]), 4), **common)
            else:
                self.add_pulse(style="const", length=float(e.cavity_length), **common)
        self.wait_after_us = 0.05
        if e.wait_qubit:
            c = cfg.device.qubit.get("cycles_add_to_R")
            if c is None:
                raise ValueError("wait_qubit: device.qubit.cycles_add_to_R is not in the config (v1 failed here too)")
            self.wait_after_us = int(c) / HW.V1_TPROC_MHZ
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        if e.cavity_drive:
            self.pulse(ch=self._ch(self.man_ch), name="cavity_drive", t=0)
        self.delay_auto()
        self.pulse(ch=self._ch(self.qubit_chs), name="probe", t=0)
        self.delay_auto(self.wait_after_us)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class PulseProbeSpectroscopyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        prog = PulseProbeSpectroscopyProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        xpts = e.start + e.step * np.arange(e.expts)
        self.data = dict(xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq))
        return self.data
