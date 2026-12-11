"""Resonator spectroscopy after an ECD sequence, on tProc v2. v1: experiments/qubit_cavity/ecd_read_spec.py (analyze,
display, save_data inherited).

Ported: ECDReadSpecProgram, ECDReadSpecExperiment. As v1, one program per readout frequency (a Python loop in
acquire(), `start` + `step` * k for k < `expts`), and acquire() first reduces the per-qubit lists in device.readout /
device.qubit / hw.soc to the scalars of cfg.expt.qubit. The program does not call MM_base_initialize (v1 was a plain
AveragerProgram): the readout plays at cfg.expt.frequency with phase 0 and device.readout.gain; it declares the lines
itself (as the resonator_spectroscopy port).

Sequence per shot (as v1): [pulse_e or pulse_f: ge pi; sync], [pulse_f: ef pi; sync], [pulse_cavity: const pulse on
the manipulate line, cavity_pulse = [freq MHz, gain DAC, length us, phase]; sync], the ECD segments of `pulse_fname`
(the ECD port's ECDSegments, with a sync after each segment, as v1), readout (no sync before it, as v1), relax_delay.

Not ported (raise): an ECD segment that drives the qubit or the cavity. v1 builds its Gaussian with
add_gauss_ecd_specific1, which neither this repository nor qick defines (git history included), so v1 failed on any
such segment. Only all-zero segments (waits on both lines) play, as in v1.

v1 behaviour kept although it looks wrong:
  * cavity_pulse[3] went to the phase register unconverted (no deg2reg): the played phase is
    cavity_pulse[3] * 360 / 2**32 deg (0 for the configured 0). The port plays that phase.
  * The ECD segment lengths are v1's tProc cycles on the generators (7.7% long), as in the ECD port, unless
    `expt.ecd_v1_length_clock=False`.

Other deviations from v1:
  * the manipulate line is declared (Nyquist zone from hw.soc) when it is used; v1 played on it undeclared.
  * the v1 mux4 / int4 readout branches are gone (the v2 image has full-speed generators only).
  * the readout window is one ADC cycle longer than the pulse, as v1.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.qubit_cavity.ecd_read_spec import ECDReadSpecExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.qubit_cavity.ecd import ECDSegments, load_ecd_file

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)


def _at(v, q=0):
    return v[q] if isinstance(v, (list, tuple)) else v


class ECDReadSpecProgram(MMProgramV2):
    def _initialize(self, cfg):
        e, soc, dev = cfg.expt, cfg.hw.soc, cfg.device
        self.res_ch, self.adc_ch = _at(soc.dacs.readout.ch), _at(soc.adcs.readout.ch)
        self.qubit_ch, self.man_ch = _at(soc.dacs.qubit.ch), _at(soc.dacs.manipulate_in.ch)
        if self.man_ch is None:
            self._unmapped("manipulate_in")
        f = float(e.frequency)
        length = float(_at(dev.readout.readout_length))
        self.declare_gen(ch=self.res_ch, nqz=_at(soc.dacs.readout.nyquist))
        self.declare_gen(ch=self.qubit_ch, nqz=_at(soc.dacs.qubit.nyquist))
        if self.man_ch not in (self.res_ch, self.qubit_ch):
            self.declare_gen(ch=self.man_ch, nqz=_at(soc.dacs.manipulate_in.nyquist))
        self.declare_readout(ch=self.adc_ch, length=length + self.cycles2us(1, ro_ch=self.adc_ch))
        self.add_readoutconfig(ch=self.adc_ch, name="res_cfg", freq=f, gen_ch=self.res_ch)
        self.add_pulse(ch=self.res_ch, name="readout", ro_ch=self.adc_ch, style="const", freq=f, phase=0,
                       gain=self.g(_at(dev.readout.gain), self.res_ch), length=length)
        p = dev.qubit.pulses
        f_ge = float(_at(dev.qubit.f_ge))
        if e.pulse_e or e.pulse_f:
            self.add_pulse(ch=self.qubit_ch, name="pi_qubit", style="arb", freq=f_ge, phase=0,
                           envelope=self._gauss_env(self.qubit_ch, _at(p.pi_ge.sigma), 4),
                           gain=self.g(_at(p.pi_ge.gain), self.qubit_ch))
        if e.pulse_f:
            self.add_pulse(ch=self.qubit_ch, name="pi_ef_qubit", style="arb", freq=float(_at(dev.qubit.f_ef)), phase=0,
                           envelope=self._gauss_env(self.qubit_ch, _at(p.pi_ef.sigma), 4),
                           gain=self.g(_at(p.pi_ef.gain), self.qubit_ch))
        if e.pulse_cavity:
            cp = e.cavity_pulse      # [freq MHz, gain DAC, length us, phase (v1: raw register value)]
            self.add_pulse(ch=self.man_ch, name="cavity", style="const", freq=float(cp[0]),
                           phase=(float(cp[3]) * 360 / 2 ** 32) % 360, gain=self.g(cp[1], self.man_ch),
                           length=float(cp[2]))
        self.f_cav = float(dev.manipulate.f_ge[e.cavity_name])
        self.segments = load_ecd_file(e.pulse_fname)
        self.ecd = ECDSegments(self, self.qubit_ch, self.man_ch, f_ge, self.f_cav,
                               e.get("ecd_v1_length_clock", True))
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
        self.ecd.play(*self.segments, gauss_allowed=False, sync_each=True)
        self.pulse(ch=self.res_ch, name="readout", t=0)
        self.trigger(ros=[self.adc_ch], t=HW.trig_offset_us(ro, 0))
        self.wait_auto()
        self.delay_auto(float(_at(ro.relax_delay)))


class ECDReadSpecExperiment(_V1Experiment):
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
            prog = ECDReadSpecProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["xpts"].append(f)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
