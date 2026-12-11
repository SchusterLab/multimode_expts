"""Ramsey on tProc v2. v1: experiments/single_qubit/t2_ramsey.py (analysis and display inherited).

Sequence as v1: reset_and_sync, [pre-active-reset pulses], [active reset], 0.1 us, [prepulse], [pi_ge if
qubit_ge_init], pi/2 (phase 0), 10 ns, wait, [echoes: two pi/2 back to back, wait] x n, 10 ns, pi/2 with phase
phase_step * k, [postpulse], [pi_ge if qubit_ge_after], measure_wrapper. Wait and second-pulse phase are two
QickSweep1D on the one loop "wait"; phase_step = 360 * ramsey_freq * step (nominal step, as v1).

v1 wait clock (kept by default, report): v1 wrote the wait register with us2cycles(t, gen_ch=qubit), i.e. in cycles of
the qubit generator's 399.36 MHz fabric clock, and `sync` counts tProc cycles of 430.08 MHz. So the v1 wait was
round(t * 399.36) / 430.08 us, 7.1 % shorter than the labelled xpts, while the phase advanced with the labelled step.
The port plays that same wait (expt.ramsey_v1_wait_clock, default True; False plays the labelled wait). On the
399.36 MHz v2 tProc the v1 step (e.g. 80 cycles of 2.325 ns for 0.2 us) cannot be hit exactly: it is snapped to the
nearest 2.504 ns cycle (0.2 us -> 74 cycles = 185.3 ns vs v1 186.0 ns; 0.05 us -> 19 cycles = 47.6 ns vs v1 46.5 ns).

Other deviations: advance_phase is ignored, as in v1 (v1 set it, then overwrote the phase register with the swept
phase). f0g1_cavity > 0 only declared an unused f0g1 envelope in v1: ignored. The int4 phase path of v1 does not apply
(all v2 generators are full speed). Reps run outermost (v2); shots are returned in v1 order. normalize=True not ported.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.MM_base import MM_base
from experiments.single_qubit.t2_ramsey import RamseyExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.hw import V1_TPROC_MHZ
from mmlab.experiments.single_qubit._sweeps import v1_shot_order, wait_sweep


class RamseyProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, self.qubits[0]
        qch = self._ch(self.qubit_chs)
        p = cfg.device.qubit.pulses
        sigma, f_test, gain = p.hpi_ge.sigma[q], self.f_ge_reg[0], p.hpi_ge.gain[q]
        if e.checkEF:
            sigma, f_test, gain = p.hpi_ef.sigma[q], self.f_ef_reg[q], p.hpi_ef.gain[q]
        if e.user_defined_freq[0]:
            f_test, gain, sigma = e.user_defined_freq[1], e.user_defined_freq[2], e.user_defined_freq[3]
        n = int(e.expts)
        self.add_loop("wait", n)
        start, step = float(e.start), float(e.step)
        if e.get("ramsey_v1_wait_clock", True):
            start = self.us2cycles(start, gen_ch=qch) / V1_TPROC_MHZ
            step = self.us2cycles(step, gen_ch=qch) / V1_TPROC_MHZ
        self.wait = wait_sweep(self, "wait", start, step, n)
        env = self._gauss_env(qch, float(sigma), 4)
        self.add_pulse(ch=qch, name="pi2_test_ram", style="arb", envelope=env, freq=f_test, phase=0, gain=self.g(gain, qch))
        phase_step = 360 * float(e.ramsey_freq) * float(e.step)
        self.add_pulse(ch=qch, name="pi2_test_ram_2", style="arb", envelope=env, freq=f_test,
                       phase=QickSweep1D("wait", 0, phase_step * (n - 1)), gain=self.g(gain, qch))

    def _pre(self, cfg, key, flag, prefix):
        e = cfg.expt
        if e.get(flag):
            pulses = self.get_prepulse_creator(e[key]).pulse.tolist() if e.gate_based else e[key]
            self.custom_pulse(cfg, pulses, prefix=prefix)

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        self.reset_and_sync()
        self._pre(cfg, "pre_active_reset_sweep_pulse", "pre_active_reset_pulse", "pre_ar_")
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto(0.1)
        self._pre(cfg, "pre_sweep_pulse", "prepulse", "pre_")
        if e.qubit_ge_init:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto(0.01)
        self.pulse(ch=qch, name="pi2_test_ram", t=0)
        self.delay_auto(0.01)
        self.delay(self.wait, tag="wait")
        if e.echoes[0]:
            for i in range(int(e.echoes[1])):
                self.pulse(ch=qch, name="pi2_test_ram", t="auto")   # v1: the registers of the first pi/2, twice
                self.pulse(ch=qch, name="pi2_test_ram", t="auto")
                self.delay_auto()
                self.delay(self.wait, tag=f"wait_echo{i}")
        self.delay_auto(0.01)
        self.pulse(ch=qch, name="pi2_test_ram_2", t=0)
        self.delay_auto()
        self._pre(cfg, "post_sweep_pulse", "postpulse", "post_")
        if e.qubit_ge_after:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto(0.01)
        self.measure_wrapper()


class RamseyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        prog = RamseyProgram(soccfg=self.soccfg, cfg=self.cfg)
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]          # readout 0, last read (after any reset lanes)
        I, Q = prog.collect_shots()
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq), idata=v1_shot_order(I), qdata=v1_shot_order(Q))
        self.prog = prog
        return self.data
