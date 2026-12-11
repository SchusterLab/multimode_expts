"""Pulse-probe ef spectroscopy on tProc v2. v1: experiments/single_qubit/pulse_probe_ef_spectroscopy.py (analyze and
display inherited).

Ported: PulseProbeEFSpectroscopyProgram, PulseProbeEFSpectroscopyExperiment. Not ported: the power sweep experiment.

Sweep: the probe frequency, `start` + `step` * k for k < `expts` (MHz), as one hardware loop (v1: a frequency
register stepped in update()). Sequence as v1, all on the qubit line back to back: pi_ge, [pi_ef if qubit_f], the probe
(flat_top, Gaussian ramps of sigma 5 ns, 4 sigma long, plateau `length` us, gain `gain` DAC units, phase 0), pi_ge;
then 0.05 us (v1 tProc cycles), the readout and relax_delay (v1 measure(): no 10-cycle sync, no phase reset).

Deviations from v1:
  * v1 was a plain RAveragerProgram with its own readout pulse at phase 0; the MM programs use
    device.readout.phase. The port keeps v1's phase 0 for this readout (a second readout pulse, "readout_ph0"), so
    I/Q are rotated as in v1. v1 also integrated one readout cycle more than readout_length (`+= 1`); v2 integrates
    readout_length.
  * v1 acquire() replaced every per-qubit list in the cfg by its entry `expt.qubit`; the port keeps the lists and
    indexes them with expt.qubit, and sets expt.qubits = [expt.qubit] when missing (the v2 base reads qubits).
  * The base program also declares the other drive lines and the standard pulses; they are not played.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.single_qubit.pulse_probe_ef_spectroscopy import PulseProbeEFSpectroscopyExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import v1_sync_us

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)
RAMP_SIGMA_US = 0.005                    # v1 us2cycles(0.005, gen_ch=qubit)


class PulseProbeEFSpectroscopyProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        self.add_pulse(ch=self.res_ch, name="readout_ph0", ro_ch=self.adc_ch, style="const", freq=self.f_res_reg[q],
                       phase=0, gain=self.g(cfg.device.readout.gain[q], self.res_ch), length=self.readout_length_us[q])
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=qch, name="probe", style="flat_top", envelope=self._gauss_env(qch, RAMP_SIGMA_US, 4),
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(e.gain, qch), length=float(e.length))
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        self.pulse(ch=qch, name="pi_qubit_ge", t=0)
        if e.qubit_f:
            self.pulse(ch=qch, name="pi_qubit_ef", t="auto")
        self.pulse(ch=qch, name="probe", t="auto")
        self.pulse(ch=qch, name="pi_qubit_ge", t="auto")
        self.delay_auto(v1_sync_us(0.05))
        self.pulse(ch=self.res_ch, name="readout_ph0", t=0)
        self.trigger(ros=[self.adc_ch], t=self.trig_offset_us[q])
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class PulseProbeEFSpectroscopyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if "qubits" not in e:
            e.qubits = [int(np.atleast_1d(e.qubit)[0])]
        prog = PulseProbeEFSpectroscopyProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        xpts = e.start + e.step * np.arange(e.expts)
        self.data = dict(xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
