"""Ramsey echo (CP / CPMG) on tProc v2. v1: experiments/single_qubit/t2_echo.py (analysis and display inherited).

Sequence as v1: pi/2, [w, pi, w] x num_pi, pi/2 with phase phase_step * k, 50 ns, readout, relax_delay; w =
(start + step * k) / (2 num_pi), one hardware loop; pi phase 0 (cp) or 90 (cpmg); phase_step = 360 * ramsey_freq * step.
The pi/2 is v1's: a Gaussian of sigma pi_ge.sigma / 2 at the pi_ge gain (not the hpi_ge calibration). No
reset_and_sync, no active reset (v1 has neither).

Deviations: v1 read device.qubit.f_ge_idle, which the BF5 config does not have (v1 fails there); the port uses
f_ge_idle when present, else f_ge. pi_ge.type other than 'gauss' raises (v1's const branch used an undefined
self.pisigma). v1 is a plain RAveragerProgram; here it is on MMProgramV2. The half-wait step is snapped to the
399.36 MHz v2 tProc clock (2.504 ns) instead of v1's 430.08 MHz; xpts stay nominal as in v1. Reps run outermost (v2).
The v1 acquire() reduced the config lists to the qubit's scalars; the v2 base indexes the lists itself.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.single_qubit.t2_echo import RamseyEchoExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import wait_sweep


class RamseyEchoProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        q, qch = self.qubits[0], self._ch(self.qubit_chs)
        p = cfg.device.qubit.pulses.pi_ge
        if p.type[q].lower() != "gauss":
            raise NotImplementedError("t2_echo with a non-gauss pi_ge: v1's const branch used an undefined self.pisigma")
        f_ge = cfg.device.qubit.get("f_ge_idle", cfg.device.qubit.f_ge)[q]
        n, num_pi = int(e.expts), int(e.num_pi)
        self.add_loop("wait", n)
        self.wait = wait_sweep(self, "wait", e.start / 2 / num_pi, e.step / 2 / num_pi, n)
        sigma, gain = float(p.sigma[q]), self.g(p.gain[q], qch)
        env2, env = self._gauss_env(qch, sigma / 2, 4), self._gauss_env(qch, sigma, 4)
        self.add_pulse(ch=qch, name="pi2_qubit", style="arb", envelope=env2, freq=f_ge, phase=0, gain=gain)
        self.add_pulse(ch=qch, name="pi_qubit", style="arb", envelope=env, freq=f_ge, phase=90 if e.cpmg else 0, gain=gain)
        phase_step = 360 * float(e.ramsey_freq) * float(e.step)
        self.add_pulse(ch=qch, name="pi2_qubit_2", style="arb", envelope=env2, freq=f_ge, gain=gain,
                       phase=QickSweep1D("wait", 0, phase_step * (n - 1)))

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        self.pulse(ch=qch, name="pi2_qubit", t=0)
        self.delay_auto()
        for i in range(int(e.num_pi)):
            self.delay_auto(self.wait, tag=f"wait_{2 * i}")
            self.pulse(ch=qch, name="pi_qubit", t=0)
            self.delay_auto(self.wait, tag=f"wait_{2 * i + 1}")
        self.pulse(ch=qch, name="pi2_qubit_2", t=0)
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class RamseyEchoExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        assert e.cp != e.cpmg, "Must select either CP or CPMG experiment!"
        prog = RamseyEchoProgram(soccfg=self.soccfg, cfg=self.cfg)
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq))
        self.prog = prog
        return self.data
