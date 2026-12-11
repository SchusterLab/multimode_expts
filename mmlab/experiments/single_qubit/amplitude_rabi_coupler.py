"""Coupler amplitude Rabi on tProc v2. v1: experiments/single_qubit/amplitude_rabi_coupler.py (analysis and display
inherited).

Sweep: the drive gain, `start` + `step` * k DAC units for k < `expts`, one hardware loop. Drive on the manipulate line
at freq (and sigma or length) from expt overrides, else device.coupler.pulses.hpi (v1 _resolve_pulse_params, with its
fallbacks). pulse_type 'gauss' (default): Gaussian of sigma, 4 sigma long; 'const': const pulse of `length`.
Sequence as v1: [active reset (get_active_reset_params)], sync, [prepulse: expt.pre_sweep_pulse as given], drive, sync,
coupler-state-selective readout swap (g0-e0, e0-f0, f0-g{man_no}, e0-f0 pi; expt.f0g1_freq overrides the f0-g pi
frequency), 0.05 us, readout, relax_delay. Data: xpts (nominal gains, as v1), avgi, avgq, amps, phases (last read).

Deviations: none intended. v1 is an MMRAveragerProgram; reps run outermost here.
"""
from __future__ import annotations

import numpy as np

from experiments.MM_base import MM_base
from experiments.single_qubit.amplitude_rabi_coupler import AmplitudeRabiCouplerExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit import _coupler as C


class AmplitudeRabiCouplerProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, mch = cfg.expt, self._ch(self.man_ch)
        ptype = e.get("pulse_type", "gauss")
        C._validate_pulse_type(ptype)
        self.pulse_type = ptype
        self.swap_pulse = C.readout_swap(self)
        n = int(e.expts)
        self.add_loop("gain", n)
        gain = self.gsweep("gain", int(e.start), int(e.start) + int(e.step) * (n - 1), mch)
        if ptype == "gauss":
            freq, sigma = C._resolve_pulse_params(cfg, names=("freq", "sigma"))
            self.add_pulse(ch=mch, name="coupler_rabi", style="arb", envelope=self._gauss_env(mch, float(sigma), 4),
                           freq=float(freq), phase=0, gain=gain)
        else:
            freq, length = C._resolve_pulse_params(cfg, names=("freq", "length"))
            self.add_pulse(ch=mch, name="coupler_rabi", style="const", freq=float(freq), phase=0, gain=gain,
                           length=float(length))
        self.delay_auto(C.INIT_SYNC_US)

    def _body(self, cfg):
        e, q, mch = cfg.expt, self.qubits[0], self._ch(self.man_ch)
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto()
        C.prepulse(self, cfg)
        self.pulse(ch=mch, name="coupler_rabi", t=0)
        self.delay_auto()
        self.custom_pulse(cfg, self.swap_pulse, prefix="swap_")
        C.finish(self, q)


class AmplitudeRabiCouplerExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        C._validate_pulse_type(e.get("pulse_type", "gauss"))
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        prog = AmplitudeRabiCouplerProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
