"""Displacement-enhanced sideband on tProc v2. v1: experiments/qubit_cavity/displacement_enhanced_sideband.py (analysis
and display inherited). Program class name as v1: DisplacementEnhancedSideband.

Sweep: the plateau of the qubit-line flat-top "wait" pulse, `start` + `step` * k (us), one program per point in a
Python loop, as v1. That pulse: freq device.qubit.f_ge + wait[1] MHz, gain wait[0] DAC, phase 90 deg, Gaussian ramps
of `ramp_sigma` (4 sigma).
Sequence as v1 (each pulse followed by a sync): [qubit_ge_prep: ge pi], [hadamard[0]: pi/2 at phase 0],
[cavity_disp_pulse[0]: displacement], wait pulse, [displacement back at 180 + cavity_disp_pulse[4] deg],
[hadamard[0]: pi/2 at hadamard[1] deg], 50 ns, readout, relax_delay. No phase reset, no active reset (v1 has neither).
pi/2: Gaussian of sigma pi_ge.sigma / 2 (4 sigma) at the pi_ge gain and f_ge, as v1. Displacement: Gaussian on the
manipulate line hw.soc.dacs.manipulate_in.ch[cavity_name], sigma cavity_disp_pulse[1] (4 sigma), freq
device.manipulate.f_ge[cavity_name], gain int(cavity_disp_pulse[2] / cavity_disp_pulse[3]) DAC.

v1 length clock (kept by default): v1 wrote the wait pulse's plateau as us2cycles(length) and its ramp sigma as
us2cycles(ramp_sigma), without gen_ch, i.e. tProc cycles (430.08 MHz) into the qubit generator (399.36 MHz cycles):
both played 7.7% longer than labelled. The port plays v1's lengths unless expt.v1_length_clock=False. Fix on `main`
first, then flip the v2 default. xpts stay the labelled lengths.
Kept from v1: the pi and pi/2 gains are pi_ge.gain[0] (not indexed by the qubit).
Deviations: v1 declared only the readout and qubit lines (not the manipulate line it plays on); here the base declares
every line. v1 is a plain AveragerProgram; here it is on MMProgramV2 (readout length without v1's +1 cycle). v1
acquire() expanded scalar cfg entries into per-qubit lists; the pinned / labdev cfg has lists already.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.qubit_cavity.displacement_enhanced_sideband import (
    DisplacementEnhancedSidebandExperiment as _V1Experiment,
)
from mmlab.base import MMProgramV2
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us


class DisplacementEnhancedSideband(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, self.qubits[0]
        qch = self._ch(self.qubit_chs)
        self.disp_ch = self._ch(cfg.hw.soc.dacs.manipulate_in.ch[e.cavity_name])
        p = cfg.device.qubit.pulses.pi_ge
        v1clk = e.get("v1_length_clock", True)
        self._named_arb(qch, "pi2", float(p.sigma[q]) / 2, 4, self.f_ge, p.gain[0])
        self._named_arb(qch, "pi2_2", float(p.sigma[q]) / 2, 4, self.f_ge, p.gain[0], phase=float(e.hadamard[1]) % 360)
        self._named_arb(qch, "pi_ge0", float(p.sigma[q]), 4, self.f_ge, p.gain[0])
        sigma = v1_length_on_gen_us(self, float(e.ramp_sigma), qch, v1clk)
        length = v1_length_on_gen_us(self, float(e.length_placeholder), qch, v1clk)
        self.add_pulse(ch=qch, name="pi_test", style="flat_top", envelope=self._gauss_env(qch, sigma, 4),
                       freq=float(cfg.device.qubit.f_ge[q]) + float(e.wait[1]), phase=90,
                       gain=self.g(e.wait[0], qch), length=length)
        d = e.cavity_disp_pulse
        if d[0]:
            f_cav = float(cfg.device.manipulate.f_ge[e.cavity_name])
            man_gain = int(d[2] / d[3])
            self._named_arb(self.disp_ch, "disp", float(d[1]), 4, f_cav, man_gain)
            self._named_arb(self.disp_ch, "disp_back", float(d[1]), 4, f_cav, man_gain, phase=(180 + float(d[4])) % 360)

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        if e.qubit_ge_prep:
            self.pulse(ch=qch, name="pi_ge0", t=0)
            self.delay_auto()
        if e.hadamard[0]:
            self.pulse(ch=qch, name="pi2", t=0)
            self.delay_auto()
        if e.cavity_disp_pulse[0]:
            self.pulse(ch=self.disp_ch, name="disp", t=0)
            self.delay_auto()
        self.pulse(ch=qch, name="pi_test", t=0)
        self.delay_auto()
        if e.cavity_disp_pulse[0]:
            self.pulse(ch=self.disp_ch, name="disp_back", t=0)
            self.delay_auto()
        if e.hadamard[0]:
            self.pulse(ch=qch, name="pi2_2", t=0)
            self.delay_auto()
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class DisplacementEnhancedSidebandExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        lengths = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = DisplacementEnhancedSideband(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["xpts"].append(length)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data
        return data
