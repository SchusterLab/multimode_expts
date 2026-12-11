"""Amplitude Rabi on the ef transition, tProc v2. v1: experiments/single_qubit/amplitude_rabi_ef.py (analysis and
display inherited).

Sweep: the gain of the ef test pulse, `start` + `step` * k (DAC units), one hardware loop (v1: a gain register).
Test pulse on the qubit line at f_ef, phase 0: pulse_type 'gauss' -> Gaussian of sigma `sigma_test` (4 sigma long),
otherwise const of length `sigma_test`. sigma_test defaults to pi_ef sigma, pulse_ge to True (as v1).
Sequence as v1: [pi_ge if pulse_ge], sync, test pulse, pi_ge right after it (t='auto', no sync), 0.05 us, readout
(v1 measure(): no 10-cycle sync), relax_delay.

Not ported (raise): sigma_test <= 0 (v1 then pulsed whatever the qubit registers last held: the pi_ge pulse, at the
swept gain, or nothing defined without pulse_ge); normalize=True (v1 normalize_calib runs v1 programs).
Deviations: v1 is a plain RAveragerProgram; here it is on MMProgramV2 (declares all lines, readout length without
v1's +1 cycle). v1's acquire() reduced the config lists to the qubit's scalars; the v2 base indexes the lists itself.
"""
from __future__ import annotations

import numpy as np

from experiments.single_qubit.amplitude_rabi_ef import AmplitudeRabiEFExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._v1_small import measure_v1


class AmplitudeRabiEFProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        qch = self._ch(self.qubit_chs)
        sigma = float(e.sigma_test)
        if sigma <= 0:
            raise NotImplementedError("sigma_test <= 0: v1 then replayed the last qubit pulse registers (pi_ge) at the "
                                      "swept gain; not ported")
        self.add_loop("gain", int(e.expts))
        gain = self.gsweep("gain", e.start, e.start + e.step * (e.expts - 1), qch)
        if e.pulse_type.lower() == "gauss":
            self.add_pulse(ch=qch, name="pi_ef_test", style="arb", envelope=self._gauss_env(qch, sigma, 4),
                           freq=self.f_ef, phase=0, gain=gain)
        else:
            self.add_pulse(ch=qch, name="pi_ef_test", style="const", freq=self.f_ef, phase=0, gain=gain, length=sigma)
        self.delay_auto(200 / HW.V1_TPROC_MHZ)            # v1 sync_all(200)

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        if e.pulse_ge:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
        self.delay_auto()
        self.pulse(ch=qch, name="pi_ef_test", t=0)
        self.pulse(ch=qch, name="pi_qubit_ge", t="auto")
        self.delay_auto(0.05)
        measure_v1(self, self.qubits[0])


class AmplitudeRabiEFExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        q = e.get("qubit", 0)
        if "sigma_test" not in e:
            e.sigma_test = self.cfg.device.qubit.pulses.pi_ef.sigma[q]
        if "pulse_ge" not in e:
            e.pulse_ge = True
        prog = AmplitudeRabiEFProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
