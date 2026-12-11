"""Coupler pulse-probe spectroscopy on tProc v2. v1: experiments/single_qubit/pulse_probe_coupler_spectroscopy.py
(analysis and display inherited, including the 2D SweepRunner path).

Sweep: the frequency of a const probe on the manipulate line (gain `gain` DAC, length `length` us),
`start` + `step` * k MHz for k < `expts`, one hardware loop. Sequence as v1: [active reset], sync, [prepulse:
expt.pre_sweep_pulse as given], [coupler_f: const coupler pi from device.coupler.pulses.pi_ge, sync], probe, sync,
[coupler_f: the same pi at phase 180, sync], coupler-state-selective readout swap (g0-e0, e0-f0, f0-g{man_no}, e0-f0
pi; expt.f0g1_freq overrides the f0-g pi frequency), 0.05 us, readout, relax_delay. Data: xpts, avgi, avgq, amps,
phases (last read).

Kept from v1 although it looks wrong: with active_reset the program calls active_reset() with its defaults (ge + ef
reset, g herald), not with get_active_reset_params(cfg) as the other coupler experiments do; v1's acquire counted the
reads from the params, so v1 could mis-count them. v2 counts the reads from the program, so the data is the last read
either way. coupler_f takes the pi from device.coupler.pulses.pi_ge only (no expt override) and always as a const
pulse (its `type` is not read), as v1.
Other deviations: none intended. v1 printed the coupler pi parameters at compile time: not here.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.single_qubit.pulse_probe_coupler_spectroscopy import (
    PulseProbeCouplerSpectroscopyExperiment as _V1Experiment)
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit import _coupler as C


class PulseProbeCouplerSpectroscopyProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, mch = cfg.expt, self._ch(self.man_ch)
        self.swap_pulse = C.readout_swap(self)
        self.coupler_f = bool(e.get("coupler_f", False))
        if self.coupler_f:
            try:
                pi_cfg = cfg.device.coupler.pulses.pi_ge
            except (AttributeError, KeyError):
                raise KeyError("coupler_f=True requires device.coupler.pulses.pi_ge in the hardware config.")
            for name, ph in (("coupler_pi", 0), ("coupler_pi_180", 180)):
                self.add_pulse(ch=mch, name=name, style="const", freq=float(pi_cfg.freq[0]), phase=ph,
                               gain=self.g(int(pi_cfg.gain[0]), mch), length=float(pi_cfg.length[0]))
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=mch, name="probe", style="const",
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(int(e.gain), mch), length=float(e.length))
        self.delay_auto(C.INIT_SYNC_US)

    def _body(self, cfg):
        e, q, mch = cfg.expt, self.qubits[0], self._ch(self.man_ch)
        if e.get("active_reset", False):
            self.active_reset()                         # v1: defaults, not get_active_reset_params (kept)
        self.delay_auto()
        C.prepulse(self, cfg)
        if self.coupler_f:
            self.pulse(ch=mch, name="coupler_pi", t=0)
            self.delay_auto()
        self.pulse(ch=mch, name="probe", t=0)
        self.delay_auto()
        if self.coupler_f:
            self.pulse(ch=mch, name="coupler_pi_180", t=0)
            self.delay_auto()
        self.custom_pulse(cfg, self.swap_pulse, prefix="swap_")
        C.finish(self, q)


class PulseProbeCouplerSpectroscopyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        prog = PulseProbeCouplerSpectroscopyProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
