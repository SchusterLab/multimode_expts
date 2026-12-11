"""Coupler length Rabi on tProc v2. v1: experiments/single_qubit/length_rabi_coupler.py (analysis and display
inherited).

Sweep: the drive length, `start` + `step` * k us, one program per point in a Python loop, as v1. Drive on the
manipulate line at freq / gain from expt overrides, else device.coupler.pulses.hpi (v1 _resolve_pulse_params, with
its fallbacks). pulse_type 'const' (default): const pulse of that length; 'gauss': Gaussian of sigma = length / 4,
4 sigma long. Sequence as v1: [active reset (get_active_reset_params)], sync, [prepulse: expt.pre_sweep_pulse as
given], [drive, sync: not at length 0], coupler-state-selective readout swap (g0-e0, e0-f0, f0-g{man_no}, e0-f0 pi;
expt.f0g1_freq overrides the f0-g pi frequency), 0.05 us, readout, relax_delay. Data: xpts (the lengths), avgi, avgq,
amps, phases (last read). v1 converted the lengths with the generator clock: no clock error.

Deviation: a length > 0 that is under one manipulate generator cycle (gauss: sigma under one cycle) raises ValueError.
v1 then skipped adding the Gaussian but still played it (unknown waveform), or wrote a 0-cycle const length; neither
can run. v1 is a plain MMAveragerProgram; here it is on MMProgramV2 (declares all lines).
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.length_rabi_coupler import LengthRabiCouplerExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit import _coupler as C


class LengthRabiCouplerProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, mch = cfg.expt, self._ch(self.man_ch)
        ptype = e.get("pulse_type", "const")
        C._validate_pulse_type(ptype)
        self.pulse_type = ptype
        self.swap_pulse = C.readout_swap(self)
        freq, gain = C._resolve_pulse_params(cfg, names=("freq", "gain"))
        self.length_us = L = float(e.length_placeholder)
        if L > 0:
            if ptype == "gauss":
                if self.us2cycles(L / 4, gen_ch=mch) == 0:
                    raise ValueError(f"gauss length {L} us: sigma = length/4 is under one generator cycle (v1 played "
                                     "a waveform it had not added)")
                self.add_pulse(ch=mch, name="coupler_len_rabi", style="arb", envelope=self._gauss_env(mch, L / 4, 4),
                               freq=float(freq), phase=0, gain=self.g(int(gain), mch))
            else:
                if self.us2cycles(L, gen_ch=mch) == 0:
                    raise ValueError(f"const length {L} us is under one generator cycle (v1 wrote a 0-cycle pulse)")
                self.add_pulse(ch=mch, name="coupler_len_rabi", style="const", freq=float(freq), phase=0,
                               gain=self.g(int(gain), mch), length=L)
        self.delay_auto(C.INIT_SYNC_US)

    def _body(self, cfg):
        e, q, mch = cfg.expt, self.qubits[0], self._ch(self.man_ch)
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto()
        C.prepulse(self, cfg)
        if self.length_us > 0:
            self.pulse(ch=mch, name="coupler_len_rabi", t=0)
            self.delay_auto()
        self.custom_pulse(cfg, self.swap_pulse, prefix="swap_")
        C.finish(self, q)


class LengthRabiCouplerExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        C._validate_pulse_type(e.get("pulse_type", "const"))
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        lengths = e.start + e.step * np.arange(e.expts)
        avgi_l, avgq_l = [], []
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = LengthRabiCouplerProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi_l.append(avgi[0][-1])
            avgq_l.append(avgq[0][-1])
        avgi, avgq = np.array(avgi_l), np.array(avgq_l)
        self.data = dict(xpts=lengths, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq))
        return self.data
