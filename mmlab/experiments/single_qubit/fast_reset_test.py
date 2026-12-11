"""Fast (active) reset test on tProc v2. v1: experiments/single_qubit/fast_reset_test.py (analyze and display
inherited).

Sweep: the gain of a Gaussian test pulse on the qubit line, start + step * k (DAC units) for k < expts, one hardware
loop; sigma expt.sigma_test (default pi_ge sigma), 4 sigma long, frequency expt.freq (f_ef with checkEF), phase 0.
Sequence as v1: sync, test pulse, sync, [active reset: readout, readout end + 2 us, ge pi if I >= expt.threshold,
50 ns, a second (check) readout followed by 2 us, 50 ns], 50 ns, readout, relax_delay. Three reads with active reset
(reset, check, final), one without. Data as v1: xpts, avgi / avgq of every read (readout, read, expt), I / Q shots in
v1's flat (expts, reps, reads) order.

Kept from v1 although it looks wrong: data has no 'amps', so the inherited analyze(fit=True) fails as in v1 (KeyError),
and its avgi / avgq are the full (1, reads, expts) arrays the inherited display slices as if 1-D. expt.pulse_ge is
read by v1 but never played: ignored.
Not ported (raise): pulse_type other than 'gauss' (v1 used self.sigma_test, which it never set: AttributeError);
sigma_test == 0 (v1 then played whatever was in the qubit registers); f0g1_cavity > 0 (reads device.QM, in no BF5
config, and its values are unused).
Deviations: the branch waits for the readout data (0.1 us, v1 wait_all) and compares with int(threshold * readout
length in readout cycles) without v1's +1 cycle; v1's wait_all() after the label is not reproduced. All lines
declared (MM_base_initialize). Reps run outermost (v2).
"""
from __future__ import annotations

import numpy as np

from experiments.single_qubit.fast_reset_test import FastResetExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._coded_pulses import v1_threshold_branch
from mmlab.experiments.single_qubit._sweeps import v1_shot_order


class FastResetProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if e.get("f0g1_cavity", 0) > 0:
            raise ValueError("f0g1_cavity > 0: v1 reads device.QM (in no BF5 config) and does not use the values")
        if e.pulse_type.lower() != "gauss":
            raise ValueError(f"pulse_type {e.pulse_type!r}: v1 played a const test pulse of length self.sigma_test, "
                             "which it never set (AttributeError)")
        self.MM_base_initialize()
        q, qch = self.qubits[0], self._ch(self.qubit_chs)
        sigma = float(e.sigma_test)
        if self.us2cycles(sigma, gen_ch=qch) == 0:
            raise ValueError("sigma_test is under one qubit generator cycle: v1 then played whatever was in the "
                             "qubit registers")
        f = self.f_ef if e.checkEF else float(e.freq)
        n = int(e.expts)
        self.add_loop("gain", n)
        self.add_pulse(ch=qch, name="pi_test", style="arb", envelope=self._gauss_env(qch, sigma, 4), freq=f, phase=0,
                       gain=self.gsweep("gain", e.start, e.start + e.step * (n - 1), qch))
        self.delay_auto(200 / HW.V1_TPROC_MHZ)                        # v1 sync_all(200)

    def _v1_measure(self, after_us):
        self._readout(self.qubits[0])
        self.wait_auto()
        self.delay_auto(after_us)

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        self.delay_auto()
        self.pulse(ch=qch, name="pi_test", t=0)
        self.delay_auto()
        if e.active_reset:
            label = self._name("LABEL_1")
            self._readout(q)
            v1_threshold_branch(self, float(e.threshold), label)
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.label(label)
            self.delay_auto(0.05)
            self._v1_measure(2.0)
            self.delay_auto(0.05)
        self.delay_auto(0.05)
        self._v1_measure(float(cfg.device.readout.relax_delay[q]))


class FastResetExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        q = e.qubits[0]
        if "sigma_test" not in e:
            e.sigma_test = self.cfg.device.qubit.pulses.pi_ge.sigma[q]
        prog = FastResetProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        I, Q = prog.collect_shots()
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=np.array(avgi), avgq=np.array(avgq),
                         I=v1_shot_order(I), Q=v1_shot_order(Q))
        return self.data
