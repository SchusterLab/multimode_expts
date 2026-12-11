"""Pulse-probe spectroscopy of the manipulate line on tProc v2. v1: experiments/single_qubit/pulse_cavity_probe_readout.py
(analyze and display inherited).

Ported: PulseProbeSpectroscopyProgram, PulseProbeSpectroscopyExperiment (same names as v1; autocal's bare name
'PulseProbeSpectroscopyExperiment' still means the single_qubit/pulse_probe_spectroscopy port, see mmlab.autocal).
Not ported: PulseProbeVoltSweepSpectroscopyExperiment. It sets a DC source handed in by the caller
(`dc_instr.set_voltage(channel=, voltage=)`); the station has no such voltage source (its flux sources are the
current-mode Yokogawas), and peripherals must go through the station.

Sweep: the probe frequency, `start` + `step` * k for k < `expts` (MHz), one hardware loop inside reps (v1 order).
Sequence as v1: [qubit ge pi if `qubit_drive`], sync, const probe on the manipulate line (`gain` DAC, `length` us,
phase 0), 50 ns, readout, relax_delay. No phase reset, no active reset (v1 has neither).

Deviations from v1:
  * v1 never declared the manipulate generator (only readout and qubit); here every line is declared by the base
    (manipulate nyquist from hw.soc.dacs.manipulate_in). v1 computed the frequency registers with the qubit
    generator's resolution and wrote them to the manipulate generator; both are 6389.76 Msps on v1, so no error.
  * v1 acquire() reduced the config lists to the qubit's scalars (expt.qubit); the v2 base indexes the lists itself.
  * v1 is a plain RAveragerProgram; here it is on MMProgramV2 (readout length without v1's +1 cycle).
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.single_qubit.pulse_cavity_probe_readout import PulseProbeSpectroscopyExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)


class PulseProbeSpectroscopyProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        mch = self._ch(self.man_ch)
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=mch, name="probe", style="const",
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(e.gain, mch), length=float(e.length))
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        if e.get("qubit_drive"):
            self.pulse(ch=self._ch(self.qubit_chs), name="pi_qubit_ge", t=0)
        self.delay_auto()
        self.pulse(ch=self._ch(self.man_ch), name="probe", t=0)
        self.delay_auto(0.05)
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
