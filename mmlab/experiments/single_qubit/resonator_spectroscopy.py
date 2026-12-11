"""Resonator spectroscopy on tProc v2. v1: experiments/single_qubit/resonator_spectroscopy.py (analyze/display inherited).

Ported: ResonatorSpectroscopyProgram, ResonatorSpectroscopyExperiment. Not ported: the power and volt sweep experiments.

As v1, one program per readout frequency (a Python loop in acquire()), and the v1 acquire() first reduces the per-qubit
lists in device.readout / device.qubit / hw.soc to the scalars of cfg.expt.qubit. The program does not call
MM_base_initialize (v1 was a plain AveragerProgram): the readout frequency is cfg.expt.frequency, not the calibrated
one, and the qubit pulses use v1's own names. It declares the lines itself with the v2 APIs.

Deviations from v1:
- the manipulate line is declared (with its Nyquist zone from hw.soc) when pulse_cavity is set; v1 played on it without
  a declaration, so its zone was whatever the board had last;
- the v1 mux4 / int4 readout branches are gone: the v2 image has full-speed generators only.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.single_qubit.resonator_spectroscopy import ResonatorSpectroscopyExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)


def _at(v, q=0):
    """A per-qubit entry: the v1 acquire() leaves scalars, a caller may pass the lists."""
    return v[q] if isinstance(v, (list, tuple)) else v


class ResonatorSpectroscopyProgram(MMProgramV2):
    def _initialize(self, cfg):
        e, soc, dev = cfg.expt, cfg.hw.soc, cfg.device
        self.res_ch, self.adc_ch = _at(soc.dacs.readout.ch), _at(soc.adcs.readout.ch)
        self.qubit_ch, self.man_ch = _at(soc.dacs.qubit.ch), _at(soc.dacs.manipulate_in.ch)
        f = float(e.frequency)
        length = float(_at(dev.readout.readout_length))

        self.declare_gen(ch=self.res_ch, nqz=_at(soc.dacs.readout.nyquist))
        self.declare_gen(ch=self.qubit_ch, nqz=_at(soc.dacs.qubit.nyquist))
        if e.pulse_cavity:
            if self.man_ch is None:
                self._unmapped("manipulate_in")
            if self.man_ch not in (self.res_ch, self.qubit_ch):
                self.declare_gen(ch=self.man_ch, nqz=_at(soc.dacs.manipulate_in.nyquist))
        # v1: readout window one ADC cycle longer than the pulse ("rounding of the clock ticks")
        self.declare_readout(ch=self.adc_ch, length=length + self.cycles2us(1, ro_ch=self.adc_ch))
        self.add_readoutconfig(ch=self.adc_ch, name="res_cfg", freq=f, gen_ch=self.res_ch)
        self.add_pulse(ch=self.res_ch, name="readout", ro_ch=self.adc_ch, style="const", freq=f, phase=0,
                       gain=self.g(_at(dev.readout.gain), self.res_ch), length=length)

        p = dev.qubit.pulses
        if e.pulse_e or e.pulse_f:
            self.add_pulse(ch=self.qubit_ch, name="pi_qubit", style="arb", freq=_at(dev.qubit.f_ge), phase=0,
                           envelope=self._gauss_env(self.qubit_ch, _at(p.pi_ge.sigma), 4),
                           gain=self.g(_at(p.pi_ge.gain), self.qubit_ch))
        if e.pulse_f:
            self.add_pulse(ch=self.qubit_ch, name="pi_ef_qubit", style="arb", freq=_at(dev.qubit.f_ef), phase=0,
                           envelope=self._gauss_env(self.qubit_ch, _at(p.pi_ef.sigma), 4),
                           gain=self.g(_at(p.pi_ef.gain), self.qubit_ch))
        if e.pulse_cavity:
            cp = e.cavity_pulse      # [freq MHz, gain DAC, length us, phase deg]
            self.add_pulse(ch=self.man_ch, name="cavity", style="const", freq=cp[0], phase=cp[3],
                           gain=self.g(cp[1], self.man_ch), length=cp[2])

        self.send_readoutconfig(ch=self.adc_ch, name="res_cfg", t=0)
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, ro = cfg.expt, cfg.device.readout
        if e.pulse_e or e.pulse_f:
            self.pulse(ch=self.qubit_ch, name="pi_qubit", t=0)
            self.delay_auto()
        if e.pulse_f:
            self.pulse(ch=self.qubit_ch, name="pi_ef_qubit", t=0)
            self.delay_auto()
        if e.pulse_cavity:
            self.pulse(ch=self.man_ch, name="cavity", t=0)
            self.delay_auto()
        # v1 measure(wait=True, syncdelay=relax_delay), no sync before it
        self.pulse(ch=self.res_ch, name="readout", t=0)
        self.trigger(ros=[self.adc_ch], t=HW.trig_offset_us(ro, 0))
        self.wait_auto()
        self.delay_auto(float(_at(ro.relax_delay)))


class ResonatorSpectroscopyExperiment(_V1Experiment):
    def acquire(self, progress=False):
        xpts = self.cfg.expt["start"] + self.cfg.expt["step"] * np.arange(self.cfg.expt["expts"])
        q_ind = self.cfg.expt.qubit
        for subcfg in (self.cfg.device.readout, self.cfg.device.qubit, self.cfg.hw.soc):
            for key, value in subcfg.items():
                if isinstance(value, list):
                    subcfg.update({key: value[q_ind]})
                elif isinstance(value, dict):
                    for key2, value2 in value.items():
                        for key3, value3 in value2.items():
                            if isinstance(value3, list):
                                value2.update({key3: value3[q_ind]})

        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for f in tqdm(xpts, disable=not progress):
            self.cfg.expt.frequency = f
            rspec = ResonatorSpectroscopyProgram(soccfg=self.soccfg, cfg=self.cfg)
            avgi, avgq = rspec.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["xpts"].append(f)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
            self.prog = rspec
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
