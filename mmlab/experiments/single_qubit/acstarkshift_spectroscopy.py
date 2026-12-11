"""AC Stark shift pulse-probe spectroscopy on tProc v2. v1: experiments/single_qubit/acstarkshift_spectroscopy.py
(analyze and display inherited).

Ported: ACStarkShiftProgram, ACStarkShiftPulseProbeExperiment. As v1, acquire() first reduces the per-qubit lists in
device.readout / device.qubit / hw.soc / expt.pump_params to cfg.expt.qubit's entries, then runs one program per pump
gain (start_gain + step_gain * k); each program sweeps the qubit probe frequency (start_f + step_f * k, one hardware
loop). The program does not call MM_base_initialize (v1 was a plain RAveragerProgram): it declares the readout, the
qubit line and the pump line (expt.pump_params: ch, nyquist) itself.

Sequence as v1: sync, a const pump (pump_freq, pump_gain, pump_length) on the pump line at the reference, a const
qubit probe (qubit_gain, qubit_length) starting at the offset v1 computed so that it ends with the pump, sync, 0.05 us,
readout (v1 measure(): no 10-cycle sync), relax_delay.

pump_params.ch is a v1 generator index: it is carried to the v2 image by its DAC port (mmlab/hw.py), like the config's
lines; a port the v2 image lacks (DAC 00, v1 gen 6) fails.

v1 clock (kept by default, report): v1 computed the probe's start as pump_length_dac - qubit_length_dac, each in its
generator's cycles (399.36 MHz on DACs 20-23, 430.08 MHz on 30, 31), and passed it as a time in 430.08 MHz tProc
cycles: on the 399.36 MHz lines the probe started about 7 % of (pump_length - qubit_length) early, so it ended before
the pump. The port plays v1's offset unless expt.acstark_v1_offset_clock=False (then the probe ends with the pump).
Deviations: none intended beyond v2 itself (the readout window stays one ADC cycle longer than the pulse, as v1 and
the resonator spectroscopy port). The v1 mux4 / int4 branches are gone (full-speed generators only).
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D
from tqdm import tqdm

from experiments.single_qubit.acstarkshift_spectroscopy import ACStarkShiftPulseProbeExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import v1_sync_us


def _at(v, q=0):
    return v[q] if isinstance(v, (list, tuple)) else v


def _v1_gen_on_v2(soccfg_v2, ch_v1: int) -> int:
    v1 = HW.load_soccfg(HW.V1_SNAPSHOT)
    port = HW.port_of_gen(v1, int(ch_v1))
    g = HW.gen_on_port(soccfg_v2, port)
    if g is None:
        raise HW.Unmapped(f"pump_params.ch {ch_v1} (DAC {port}) has no generator on this firmware image")
    return g


class ACStarkShiftProgram(MMProgramV2):
    def _initialize(self, cfg):
        e, soc, dev = cfg.expt, cfg.hw.soc, cfg.device
        pp = e.pump_params
        self.res_ch, self.adc_ch = _at(soc.dacs.readout.ch), _at(soc.adcs.readout.ch)
        self.qubit_ch = qch = _at(soc.dacs.qubit.ch)
        self.pump_ch_v1 = int(_at(pp.ch))
        self.pump_ch = pch = _v1_gen_on_v2(self.soccfg, self.pump_ch_v1)
        if pch == qch:
            raise ValueError("the pump line is the qubit line (v1 asserted they differ)")
        length = float(_at(dev.readout.readout_length))
        self.declare_gen(ch=self.res_ch, nqz=_at(soc.dacs.readout.nyquist))
        self.declare_gen(ch=qch, nqz=_at(soc.dacs.qubit.nyquist))
        if pch != self.res_ch:
            self.declare_gen(ch=pch, nqz=_at(pp.nyquist))
        self.declare_readout(ch=self.adc_ch, length=length + self.cycles2us(1, ro_ch=self.adc_ch))
        f_res = float(_at(dev.readout.frequency))
        self.add_readoutconfig(ch=self.adc_ch, name="res_cfg", freq=f_res, gen_ch=self.res_ch)
        self.add_pulse(ch=self.res_ch, name="readout", ro_ch=self.adc_ch, style="const", freq=f_res, phase=0,
                       gain=self.g(_at(dev.readout.gain), self.res_ch), length=length)
        pl, ql = float(e.pump_length), float(e.qubit_length)
        self.add_pulse(ch=pch, name="pump", style="const", freq=float(e.pump_freq), phase=0,
                       gain=self.g(e.pump_gain, pch), length=pl)
        n = int(e.expts)
        self.add_loop("freq", n)
        self.add_pulse(ch=qch, name="probe", style="const",
                       freq=QickSweep1D("freq", float(e.start), float(e.start) + float(e.step) * (n - 1)), phase=0,
                       gain=self.g(e.qubit_gain, qch), length=ql)
        if e.get("acstark_v1_offset_clock", True):
            v1 = HW.load_soccfg(HW.V1_SNAPSHOT)
            q_v1 = HW.gen_on_port(v1, HW.port_of_gen(self.soccfg, qch))
            ff_p, ff_q = v1["gens"][self.pump_ch_v1]["f_fabric"], v1["gens"][q_v1]["f_fabric"]
            cyc = int(np.round(pl * ff_p)) - int(np.round(ql * ff_q))       # v1 us2cycles(gen_ch=...) each
            self.probe_t = cyc / HW.V1_TPROC_MHZ
        else:
            self.probe_t = pl - ql
        self.send_readoutconfig(ch=self.adc_ch, name="res_cfg", t=0)
        self.delay_auto(200 / HW.V1_TPROC_MHZ)                               # v1 synci(200)

    def _body(self, cfg):
        ro = cfg.device.readout
        self.delay_auto()
        self.pulse(ch=self.pump_ch, name="pump", t=0)
        self.pulse(ch=self.qubit_ch, name="probe", t=self.probe_t)
        self.delay_auto(v1_sync_us(0.05))
        self.pulse(ch=self.res_ch, name="readout", t=0)
        self.trigger(ros=[self.adc_ch], t=HW.trig_offset_us(ro, 0))
        self.wait_auto()
        self.delay_auto(float(_at(ro.relax_delay)))


class ACStarkShiftPulseProbeExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        q_ind = e.qubit
        for subcfg in (self.cfg.device.readout, self.cfg.device.qubit, self.cfg.hw.soc, e.pump_params):
            for key, value in subcfg.items():
                if isinstance(value, list):
                    subcfg.update({key: value[q_ind]})
                elif isinstance(value, dict):
                    for value2 in value.values():
                        for key3, value3 in value2.items():
                            if isinstance(value3, list):
                                value2.update({key3: value3[q_ind]})
        freqpts = e.start_f + e.step_f * np.arange(e.expts_f)
        gainpts = e.start_gain + e.step_gain * np.arange(e.expts_gain)
        data = {"gainpts": gainpts, "freqpts": freqpts, "avgi": [], "avgq": [], "amps": [], "phases": []}
        e.start, e.step, e.expts = e.start_f, e.step_f, e.expts_f
        for gain in tqdm(gainpts, disable=not progress):
            e.pump_gain = gain
            prog = ACStarkShiftProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
