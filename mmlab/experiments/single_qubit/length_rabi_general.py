"""Qubit-line length Rabi at any frequency on tProc v2. v1: experiments/single_qubit/length_rabi_general.py (analysis
and display inherited).

Sweep: the plateau of a flat-top pulse on the qubit line (freq `freq`, gain `gain` DAC, phase 0, Gaussian ramps of
`ramp_sigma`, 6 sigma), `start` + `step` * k (us), one program per point in a Python loop, as v1; not played for a
length <= 0.
Sequence as v1: sync, [prepulse], [ge pi, sync if pi_ge_before], [ef pi, sync if pi_ef_before], [test pulse, sync],
[ge pi, sync if pi_ge_after], 50 ns, readout, relax_delay. No phase reset (v1 has none).

v1 length clock (kept by default): v1 wrote the plateau as us2cycles(length) and the ramp sigma as
us2cycles(ramp_sigma), without gen_ch, i.e. in tProc cycles (430.08 MHz), into the qubit generator, which counts
399.36 MHz cycles: the plateau and the ramps played 7.7% longer than labelled (plateau round(t * 430.08) / 399.36 us).
The port plays v1's lengths unless expt.v1_length_clock=False (then the labelled lengths). Same fix as for Ramsey: fix
on `main` first, then flip the v2 default. xpts stay the labelled lengths.
v1 computed the test frequency with freq2reg(freq) on gen 0 (the sideband line); gens 0 and 2 have the same sampling
rate on v1, so the frequency is right.

Not ported (raise): use_arb_waveform (v1 calls add_flat_top_gauss, which neither qick nor MM_base has: v1
AttributeError); active_reset (v1's acquire() fails with a NameError, MM_base is not imported there, and its program
plays no reset).
Deviations: v1 declared only the readout and qubit lines; here the base declares every line. v1 acquire() expanded
scalar cfg entries into per-qubit lists; the pinned / labdev cfg has lists already.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.single_qubit.length_rabi_general import LengthRabiGeneralExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us


class LengthRabiGeneralProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if e.use_arb_waveform:
            raise NotImplementedError("use_arb_waveform: v1 calls add_flat_top_gauss, which does not exist (v1 "
                                      "AttributeError)")
        self.MM_base_initialize()
        qch = self._ch(self.qubit_chs)
        v1clk = e.get("v1_length_clock", True)
        self.has_test = e.length_placeholder > 0
        if self.has_test:
            sigma = v1_length_on_gen_us(self, float(e.ramp_sigma), qch, v1clk)
            length = v1_length_on_gen_us(self, float(e.length_placeholder), qch, v1clk)
            self.add_pulse(ch=qch, name="pi_test", style="flat_top", envelope=self._gauss_env(qch, sigma, 6),
                           freq=float(e.freq), phase=0, gain=self.g(e.gain, qch), length=length)

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        self.delay_auto()
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse)
        if e.pi_ge_before:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto()
        if e.pi_ef_before:
            self.pulse(ch=qch, name="pi_qubit_ef", t=0)
            self.delay_auto()
        if self.has_test:
            self.pulse(ch=qch, name="pi_test", t="auto")
            self.delay_auto()
        if e.pi_ge_after:
            # t="auto" (= the reference after the sync): t=0 made qick warn of a ~1e-17 us float leftover
            self.pulse(ch=qch, name="pi_qubit_ge", t="auto")
            self.delay_auto()
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class LengthRabiGeneralExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("active_reset", False):
            raise NotImplementedError("active_reset: v1's acquire() fails (NameError: MM_base) and its program plays "
                                      "no reset; not ported")
        lengths = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = LengthRabiGeneralProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][-1], avgq[0][-1]
            data["xpts"].append(length)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data
        return data
