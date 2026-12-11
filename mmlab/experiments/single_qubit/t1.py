"""T1 on tProc v2. v1: experiments/single_qubit/t1.py (analysis and display inherited).

Sequence as v1: pi_ge [then pi_ef right after it if qubit_ef], wait = start + step * k (one hardware loop), 50 ns,
[pi_ge if qubit_ef], readout, relax_delay. No reset_and_sync, no active reset (v1 has neither).

Kept from v1 although it looks wrong (report, not fixed):
  * qubit_ef: the final pi_ge and the readout start at the same time (v1 measure() at the time of that pulse), so the
    readout tone overlaps the pi pulse;
  * pi_ge.type != 'gauss': a const pulse of length sigma with gain = expt.start (the wait start), as v1.
Deviations: v1 is a plain RAveragerProgram; here it is on MMProgramV2 (declares all lines, readout length without
v1's +1 cycle). The wait step is snapped to the 399.36 MHz v2 tProc clock (2.504 ns) instead of v1's 430.08 MHz
(2.325 ns); xpts stay the nominal start + step * k as in v1. Reps run outermost (v2); shots are returned in v1 order.
The v1 acquire() reduced the config lists to the qubit's scalars; the v2 base indexes the lists itself.
"""
from __future__ import annotations

import numpy as np

from experiments.single_qubit.t1 import T1Experiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import v1_shot_order, wait_sweep


class T1Program(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        q, qch = self.qubits[0], self._ch(self.qubit_chs)
        self.add_loop("wait", int(e.expts))
        self.wait = wait_sweep(self, "wait", float(e.start), float(e.step), int(e.expts))
        p = cfg.device.qubit.pulses.pi_ge
        if p.type[q].lower() == "gauss":
            self.pi_name = "pi_qubit_ge"                    # base: pi_ge sigma, 4 sigma, f_ge, pi_ge gain
        else:
            self.pi_name = "t1_pi_const"
            self.add_pulse(ch=qch, name=self.pi_name, style="const", freq=self.f_ge, phase=0,
                           gain=self.g(e.start, qch), length=float(p.sigma[q]))

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        self.pulse(ch=qch, name=self.pi_name, t=0)
        if e.qubit_ef:
            self.pulse(ch=qch, name="pi_qubit_ef", t="auto")
        self.delay_auto()
        self.delay(self.wait, tag="wait")
        self.delay_auto(0.05)
        if e.qubit_ef:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class T1Experiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        prog = T1Program(soccfg=self.soccfg, cfg=self.cfg)
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        I, Q = prog.collect_shots()
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq), I=v1_shot_order(I), Q=v1_shot_order(Q))
        self.prog = prog
        return self.data
