"""Amplitude Rabi on tProc v2. v1: experiments/single_qubit/amplitude_rabi.py (analysis and display inherited).

Sweep: the test pulse gain, `start` + `step` * k for k < `expts`, in DAC units (as in v1), as one hardware loop.
Deviation from v1, flat_top only: v1 wrote the swept register to both the ramp and the plateau gain, so the ramps
played at half the plateau's amplitude; v2's flat_top keeps them matched. The plateau amplitude is the same for start=0.
"""
from __future__ import annotations

import numpy as np

from experiments.single_qubit.amplitude_rabi import AmplitudeRabiExperiment as _V1Experiment
from mmlab.base import MMProgramV2


class AmplitudeRabiProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, 0
        qch = self._ch(self.qubit_chs)
        f_test = self.f_ef if e.checkEF else self.f_ge
        if e.get("user_defined_freq", [False])[0]:
            f_test = e.user_defined_freq[1]
        self.add_loop("gain", int(e.expts))
        gain = self.gsweep("gain", e.start, e.start + e.step * (e.expts - 1), qch)
        sigma, ptype = float(e.sigma_test), e.pulse_type.lower()
        self.has_test = sigma > 0
        if not self.has_test:
            return
        if ptype in ("gauss", "flat_top"):
            env = self._gauss_env(qch, sigma, 4)
            if ptype == "gauss":
                self.add_pulse(ch=qch, name="pi_test", style="arb", envelope=env, freq=f_test, phase=0, gain=gain)
            else:
                self.add_pulse(ch=qch, name="pi_test", style="flat_top", envelope=env, freq=f_test, phase=0, gain=gain,
                               length=float(e.flat_length))
        elif ptype == "drag":
            raise NotImplementedError("drag test pulse: v1 referenced a 'pi_test_drag' waveform it never added")
        else:
            self.add_pulse(ch=qch, name="pi_test", style="const", freq=f_test, phase=0, gain=gain, length=sigma)

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        if e.get("pulse_ge_init"):
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto(self.cycles2us(1))
        if e.prepulse:
            pre = self.get_prepulse_creator(e.pre_sweep_pulse).pulse.tolist() if e.gate_based else e.pre_sweep_pulse
            self.custom_pulse(cfg, pre, prefix="pre_")
        if self.has_test:
            self.pulse(ch=qch, name="pi_test", t=0)
        self.delay_auto()
        if e.postpulse:
            self.custom_pulse(cfg, e.post_sweep_pulse, prefix="post")
        if e.get("pulse_ge_after"):
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto(self.cycles2us(1))
        self.measure_wrapper()


class AmplitudeRabiExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("checkZZ"):
            raise NotImplementedError("checkZZ (two-qubit) is not used on BF5 and is not ported")
        if "sigma_test" not in e:
            e.sigma_test = self.cfg.device.qubit.pulses.pi_ge.sigma[e.qubits[0]]
        if e.get("single_shot"):
            raise NotImplementedError("single_shot=True needs the v2 HistogramProgram (mmlab single_shot port)")
        prog = AmplitudeRabiProgram(soccfg=self.soccfg, cfg=self.cfg)
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]          # readout 0, last read (after any reset lanes)
        xpts = e.start + e.step * np.arange(e.expts)
        self.data = dict(xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        self.prog = prog
        return self.data
