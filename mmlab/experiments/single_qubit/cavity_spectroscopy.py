"""Cavity (transmission) spectroscopy on tProc v2. v1: experiments/single_qubit/cavity_spectroscopy.py (analyze and
display inherited).

As v1: one program per drive frequency (a Python loop in acquire()); the drive is a const tone on the manipulate line
(cavity_name 'manipulate'; any other name: the storage line), gain expt.drive_gain (DAC), 5 x the readout length long,
read on the cavity_out ADC at the same frequency, the readout window 5 x the readout length (+1 readout cycle, v1).
Sequence as v1: [pi_ge if pulse_e or pulse_f], sync, [pi_ef if pulse_f], sync, 50 ns, then together the drive, the ADC
trigger at device.readout.trig_offset and, with RF_modulation[0], a const tone on the flux line
(RF_modulation = [on, freq MHz, gain DAC, 'low' -> flux_low, else flux_high]) of the drive's length; then relax_delay.
The v1 acquire() reduces device.manipulate / device.storage (by cavity_name), device.qubit and hw.soc to the scalars of
cfg.expt.qubit; kept (the program reads both forms).

Deviations:
- cavity_out and readout are the same dynamic readout on the v2 image (ADC 20); v1 used the cavity_out PFB channel.
- The storage line (DAC 00) has no port on the v2 image: cavity_name other than 'manipulate' raises (mmlab/hw.py).
- RF_modulation[3] == 'flux_storage' raises: there is no flux_storage line in any BF5 config (v1 failed too).
- The drive pulse plays phase 0, as v1; v1 passed the whole trig_offset list to measure(); here entry 0.
- No MM_base_initialize (v1 was a plain AveragerProgram): only the drive, qubit and flux lines are declared.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.single_qubit.cavity_spectroscopy import CavitySpectroscopyExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)


def _at(v, q=0):
    return v[q] if isinstance(v, (list, tuple)) else v


class CavitySpectroscopyProgram(MMProgramV2):
    def _initialize(self, cfg):
        e, soc, dev = cfg.expt, cfg.hw.soc, cfg.device
        if e.cavity_name == "manipulate":
            self.res_ch = _at(soc.dacs.manipulate_in.ch)
            nqz = _at(soc.dacs.manipulate_in.nyquist)
        else:
            self.res_ch = _at(soc.dacs.storage_in.ch)
            nqz = _at(soc.dacs.storage_in.nyquist)
            if self.res_ch is None:
                self._unmapped("storage_in")
        self.adc_ch = _at(soc.adcs.cavity_out.ch)
        self.qubit_ch = _at(soc.dacs.qubit.ch)
        f = float(e.frequency)
        self.length_us = 5 * float(_at(dev.readout.readout_length))
        self.readout_lengths_adc = [self.us2cycles(self.length_us, ro_ch=self.adc_ch)]

        self.declare_gen(ch=self.res_ch, nqz=nqz)
        if self.qubit_ch != self.res_ch:
            self.declare_gen(ch=self.qubit_ch, nqz=_at(soc.dacs.qubit.nyquist))
        rf = e.RF_modulation
        self.rf_on = bool(rf[0])
        if rf[3] == "flux_storage":
            raise ValueError("RF_modulation[3]='flux_storage': no flux_storage line in hw.soc.dacs (v1 failed too)")
        role = "flux_low" if rf[3] == "low" else "flux_high"
        self.rf_ch = _at(soc.dacs[role].ch)
        if self.rf_ch not in (self.res_ch, self.qubit_ch):
            self.declare_gen(ch=self.rf_ch, nqz=_at(soc.dacs[role].nyquist))
        # v1: readout window one ADC cycle longer than the pulse
        self.declare_readout(ch=self.adc_ch, length=self.length_us + self.cycles2us(1, ro_ch=self.adc_ch))
        self.add_readoutconfig(ch=self.adc_ch, name="cav_cfg", freq=f, gen_ch=self.res_ch)
        self.add_pulse(ch=self.res_ch, name="drive", ro_ch=self.adc_ch, style="const", freq=f, phase=0,
                       gain=self.g(e.drive_gain, self.res_ch), length=self.length_us)
        p = dev.qubit.pulses
        if e.pulse_e or e.pulse_f:
            self.add_pulse(ch=self.qubit_ch, name="pi_qubit", style="arb", freq=_at(dev.qubit.f_ge), phase=0,
                           envelope=self._gauss_env(self.qubit_ch, _at(p.pi_ge.sigma), 4),
                           gain=self.g(_at(p.pi_ge.gain), self.qubit_ch))
        if e.pulse_f:
            self.add_pulse(ch=self.qubit_ch, name="pi_ef_qubit", style="arb", freq=_at(dev.qubit.f_ef), phase=0,
                           envelope=self._gauss_env(self.qubit_ch, _at(p.pi_ef.sigma), 4),
                           gain=self.g(_at(p.pi_ef.gain), self.qubit_ch))
        if self.rf_on:
            self.add_pulse(ch=self.rf_ch, name="rf_mod", style="const", freq=float(rf[1]), phase=0,
                           gain=self.g(rf[2], self.rf_ch), length=self.length_us)
        self.send_readoutconfig(ch=self.adc_ch, name="cav_cfg", t=0)
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, ro = cfg.expt, cfg.device.readout
        if e.pulse_e or e.pulse_f:
            self.pulse(ch=self.qubit_ch, name="pi_qubit", t=0)
            self.delay_auto()
        if e.pulse_f:
            self.pulse(ch=self.qubit_ch, name="pi_ef_qubit", t=0)
            self.delay_auto()
        self.delay_auto(0.05)
        if self.rf_on:
            self.pulse(ch=self.rf_ch, name="rf_mod", t=0)
        self.pulse(ch=self.res_ch, name="drive", t=0)
        self.trigger(ros=[self.adc_ch], t=HW.trig_offset_us(ro, 0))
        self.wait_auto()
        self.delay_auto(float(_at(ro.relax_delay)))


class CavitySpectroscopyExperiment(_V1Experiment):
    def acquire(self, progress=False):
        e = self.cfg.expt
        xpts = e["start"] + e["step"] * np.arange(e["expts"])
        q_ind = e.qubit
        cav = self.cfg.device.manipulate if e.cavity_name == "manipulate" else self.cfg.device.storage
        for subcfg in (cav, self.cfg.device.qubit, self.cfg.hw.soc):
            for key, value in subcfg.items():
                if str(key).startswith("_"):
                    continue                     # the attached swap datasets (not in a v1 cfg)
                if isinstance(value, list):
                    subcfg.update({key: value[q_ind]})
                elif isinstance(value, dict):
                    for key2, value2 in value.items():
                        for key3, value3 in value2.items():
                            if isinstance(value3, list):
                                value2.update({key3: value3[q_ind]})
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for f in tqdm(xpts, disable=not progress):
            e.frequency = f
            prog = CavitySpectroscopyProgram(soccfg=self.soccfg, cfg=self.cfg)
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["xpts"].append(f)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
            self.prog = prog
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
