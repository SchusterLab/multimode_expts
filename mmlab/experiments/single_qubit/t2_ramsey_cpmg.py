"""Qubit Ramsey / CPMG on tProc v2. v1: experiments/single_qubit/t2_ramsey_cpmg.py (analyze, display, save_data
inherited).

Ported: RamseyCPMGProgram, RamseyCPMGExperiment.

Sequence as v1: reset_and_sync, [pre-active-reset table], [active reset], 0.1 us, [prepulse], [checkEF and ef_init:
ge pi, 10 ns], pi/2 (phase 0), 10 ns, sync, wait tau/(2N), [10 ns, pi at 90 deg, sync, wait tau/N (tau/(2N) after
the last pi), sync] x N, 10 ns, pi/2 at the swept phase, sync, [ef wrap: ge pi, 10 ns], measure_wrapper. N = echoes
(0: plain Ramsey, one wait tau). The pi/2 is hpi_ge (hpi_ef with checkEF; user_defined_freq: its freq, gain, sigma);
the echo pi is the calibrated pi_ge / pi_ef (sigma, gain) at 90 deg, or with user_defined_freq the pi/2's envelope at
twice its gain. One hardware loop "wait": the waits and the second pi/2's phase k * 360 * ramsey_freq * step.

v1 wait clock (kept by default, report): as v1 Ramsey (docs/labdev/port.md), v1 wrote each wait segment with
us2cycles(t, gen_ch=qubit) (399.36 MHz generator cycles) and waited that many 430.08 MHz tProc cycles: every segment
is 7.1 % shorter than labelled while the phase advances with the labelled step. The port plays v1's waits unless
expt.ramsey_v1_wait_clock=False. Segments are rounded as v1: start/(2N), start/N, step/(2N), step/N each on its own;
the step is then snapped to the nearest 2.504 ns v2 tProc cycle (mmlab _sweeps.wait_sweep).

Kept from v1: advance_phase is ignored (v1 set it, then overwrote the phase register with the swept phase).
Deviations: v1's update() added 10 ns syncs between shots: dropped. The int4 phase path of v1 does not apply (all v2
generators are full speed). Reps run outermost (v2). v1 printed f_ge / f_ef and a linear-response warning for
user_defined_freq echoes: the warning is kept, the prints are not.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.MM_base import MM_base
from experiments.single_qubit.t2_ramsey_cpmg import RamseyCPMGExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.hw import V1_TPROC_MHZ
from mmlab.experiments.single_qubit._sweeps import v1_sync_us, wait_sweep


class RamseyCPMGProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, self.qubits[0]
        qch = self._ch(self.qubit_chs)
        p = cfg.device.qubit.pulses
        self.checkEF = bool(e.get("checkEF", False))
        self.do_ge_wrap = self.checkEF and bool(e.get("ef_init", True))
        self.N = int(e.get("echoes", 0))
        sigma, f_test, gain = p.hpi_ge.sigma[q], self.f_ge, p.hpi_ge.gain[q]
        echo = (p.pi_ge.sigma[q], self.f_ge, self.pi_ge_gain)
        if self.checkEF:
            sigma, f_test, gain = p.hpi_ef.sigma[q], self.f_ef, p.hpi_ef.gain[q]
            echo = (p.pi_ef.sigma[q], self.f_ef, self.pi_ef_gain)
        ud = e.get("user_defined_freq", [False])
        if ud[0]:
            f_test, gain, sigma = ud[1], ud[2], ud[3]
            echo = (sigma, f_test, int(round(2 * gain)))
            if self.N >= 1:
                print("[t2_ramsey_cpmg] WARNING: user_defined_freq CPMG echo pi derived as 2x hpi gain on the "
                      "hpi-width waveform (linear-response assumption — verify pulse not near DAC/amp saturation).")
        n = int(e.expts)
        self.add_loop("wait", n)
        env = self._gauss_env(qch, float(sigma), 4)
        self.add_pulse(ch=qch, name="pi2_test_ram", style="arb", envelope=env, freq=float(f_test), phase=0,
                       gain=self.g(gain, qch))
        phase_step = 360 * float(e.ramsey_freq) * float(e.step)
        self.add_pulse(ch=qch, name="pi2_test_ram_2", style="arb", envelope=env, freq=float(f_test),
                       phase=QickSweep1D("wait", 0, phase_step * (n - 1)) if n > 1 else 0.0, gain=self.g(gain, qch))
        if self.N >= 1:
            self.add_pulse(ch=qch, name="cpmg_pi", style="arb", envelope=self._gauss_env(qch, float(echo[0]), 4),
                           freq=float(echo[1]), phase=90, gain=self.g(echo[2], qch))

        v1clock = e.get("ramsey_v1_wait_clock", True)

        def seg(t):
            return self.us2cycles(t, gen_ch=qch) / V1_TPROC_MHZ if v1clock else t

        start, step = float(e.start), float(e.step)
        if self.N >= 1:
            self.wait_end = wait_sweep(self, "wait", seg(start / (2 * self.N)), seg(step / (2 * self.N)), n)
            self.wait_mid = wait_sweep(self, "wait", seg(start / self.N), seg(step / self.N), n)
        else:
            self.wait_end = wait_sweep(self, "wait", seg(start), seg(step), n)
        self.delay_auto(200 / V1_TPROC_MHZ)                                  # v1 sync_all(200)

    def _table(self, cfg, key, prefix):
        e = cfg.expt
        pulses = self.get_prepulse_creator(e[key]).pulse.tolist() if e.get("gate_based", False) else e[key]
        self.custom_pulse(cfg, pulses, prefix=prefix)

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        gap = v1_sync_us(0.01)
        self.reset_and_sync()
        if e.get("pre_active_reset_pulse", False):
            self._table(cfg, "pre_active_reset_sweep_pulse", "pre_ar_")
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto(v1_sync_us(0.1))
        if e.get("prepulse", False):
            self._table(cfg, "pre_sweep_pulse", "pre_")
        if self.do_ge_wrap:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto(gap)
        self.pulse(ch=qch, name="pi2_test_ram", t=0)
        self.delay_auto(gap)
        self.delay_auto()
        self.delay(self.wait_end, tag="wait")
        for k in range(self.N):
            self.delay_auto(gap)
            self.pulse(ch=qch, name="cpmg_pi", t=0)
            self.delay_auto()
            self.delay(self.wait_end if k == self.N - 1 else self.wait_mid, tag=f"wait_echo{k}")
            self.delay_auto()
        self.delay_auto(gap)
        self.pulse(ch=qch, name="pi2_test_ram_2", t=0)
        self.delay_auto()
        if self.do_ge_wrap:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto(gap)
        self.measure_wrapper()


class RamseyCPMGExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        prog = RamseyCPMGProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
