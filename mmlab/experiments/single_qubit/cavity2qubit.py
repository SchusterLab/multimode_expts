"""Cavity-to-qubit timing sweep on tProc v2. v1: experiments/single_qubit/cavity2qubit.py (analysis and display
inherited).

Sweep: `length_placeholder` = `start` + `step` * k, in GENERATOR CYCLES (v1 wrote it straight into a length register),
one program per point in a Python loop, as v1. Sequence as v1, all from one sync: a zero-gain const pulse of that many
qubit-generator cycles on the qubit line (x > 2) or of -x manipulate-generator cycles on the manipulate line (x < -2),
none otherwise; then on the qubit line, back to back after it: resolved pi (qubit_resolved_pi = [freq, gain, sigma,
wait]: Gaussian of sigma, 4 sigma), a zero-gain const of `wait` us, the resolved pi again; the prepulse rows (const
only, old line codes 1 flux_low, 3 flux_high, 4 storage_in, 6 manipulate_in) each at t='auto' on its own line, i.e.
from the start for an idle line; 0.05 us after all; readout (v1 measure(): no 10-cycle sync), relax_delay. So x > 0
delays the qubit pair relative to the cavity prepulse and x < 0 delays a manipulate-line prepulse relative to it.

v1 clock bug (kept by default, report): v1 converted the `wait` between the two resolved pi pulses with us2cycles()
without gen_ch (430.08 MHz tProc cycles) and wrote it into the qubit generator's length register (399.36 MHz fabric
cycles): the wait was ~7.7 % longer than requested. Kept unless `expt.c2q_v1_length_clock=False`.
Kept from v1: |x| <= 2 plays no delay pulse; fractional cycle counts are truncated (v1 np.uint16).
Not ported (raise): prepulse line code 5 (v1 reads self.flux_storage_ch, which it never sets) and 2 (unmapped in v1:
it reused the previous row's line or failed); code 4 (storage_in) has no port on the v2 image.
Deviations: v1 declared only the readout and qubit generators; MMProgramV2 declares every line with its Nyquist zone.
Readout length without v1's +1 cycle.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.single_qubit.cavity2qubit import Cavity2QubitSweepExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us
from mmlab.experiments.single_qubit._v1_small import measure_v1, play_v1_role_table


class Cavity2QubitSweepProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        self.MM_base_initialize()
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        rp = e.qubit_resolved_pi
        f = float(rp[0])
        x = float(e.length_placeholder)
        self.delay_line = None
        if x > 2 or x < -2:
            self.delay_line = qch if x > 2 else mch
            n = int(np.uint16(abs(x)))
            self.add_pulse(ch=self.delay_line, name="c2q_delay", style="const", freq=f, phase=0, gain=0,
                           length=self.cycles2us(n, gen_ch=self.delay_line))
        self.add_pulse(ch=qch, name="pi_qubit_resolved", style="arb", envelope=self._gauss_env(qch, float(rp[2]), 4),
                       freq=f, phase=0, gain=self.g(rp[1], qch))
        wait = v1_length_on_gen_us(self, float(rp[3]), qch, bool(e.get("c2q_v1_length_clock", True)))
        self.add_pulse(ch=qch, name="resolved_wait", style="const", freq=f, phase=0, gain=0, length=wait)
        self.delay_auto(0.2)                                # v1 sync_all(us2cycles(0.2))

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        self.delay_auto()
        if self.delay_line is not None:
            self.pulse(ch=self.delay_line, name="c2q_delay", t="auto")
        for name in ("pi_qubit_resolved", "resolved_wait", "pi_qubit_resolved"):
            self.pulse(ch=qch, name=name, t="auto")
        if e.prepulse:
            play_v1_role_table(self, e.pre_sweep_pulse, prefix="pre", allowed=(1, 3, 4, 6), shapes=False)
        self.delay_auto(0.05)
        measure_v1(self, self.qubits[0])


class Cavity2QubitSweepExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        lengths = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = Cavity2QubitSweepProgram(soccfg=self.soccfg, cfg=self.cfg)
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
