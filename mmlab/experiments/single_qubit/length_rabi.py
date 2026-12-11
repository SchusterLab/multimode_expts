"""Qubit length Rabi on tProc v2. v1: experiments/single_qubit/length_rabi.py (analysis and display inherited).

Sweep: the test pulse length, `start` + `step` * k (us), one program per point in a Python loop, as v1. Test pulse on
the qubit line, phase 0: pulse_type 'gauss' -> Gaussian of sigma = length (4 sigma long); 'const' -> const pulse of
that length. Freq f_ge (f_ef with checkEF); gain `gain` if given, else pi_ge gain (pi_ef gain with checkEF). It plays
`repeat_time` times, each followed by a sync, and not at all when the length is under half a qubit generator cycle
(v1: us2cycles(length, gen_ch) == 0). v1 converted the lengths with the generator clock: no clock error.
Sequence as v1: [checkEF and pulse_ge: ge pi, 5 v1 tProc cycles], test pulse(s), 50 ns, [checkEF: ge pi], sync,
readout, relax_delay. No phase reset, no active reset (v1 has neither).

Kept from v1: with checkEF the closing ge pi plays even when pulse_ge is False.
Not ported (raise): checkZZ (two qubits, not on BF5); pre_pulse (v1 reads cfg.prepulse_qubit, which no BF5 config
has, plays its `length` entries as gains and its frequencies unconverted; it cannot run); pulse types other than
'gauss' / 'const' (v1 plays a 'pi_test' waveform it only adds for 'gauss').
Deviations: v1 ended with sync_all(0.05), i.e. 0.05 tProc cycles (truncated to 0): a plain sync here. v1 is a plain
AveragerProgram; here it is on MMProgramV2 (declares all lines, readout length without v1's +1 cycle). v1 acquire()
expanded scalar cfg entries into per-qubit lists; the pinned / labdev cfg has lists already.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.single_qubit.length_rabi import LengthRabiExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2


class LengthRabiProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if e.get("checkZZ"):
            raise NotImplementedError("checkZZ (two-qubit) is not used on BF5 and is not ported")
        if e.get("pre_pulse"):
            raise NotImplementedError("pre_pulse: v1 reads cfg.prepulse_qubit (in no BF5 config) and plays its "
                                      "lengths as gains; it cannot run")
        self.MM_base_initialize()
        q, qch = self.qubits[0], self._ch(self.qubit_chs)
        p = cfg.device.qubit.pulses
        f, gain = self.f_ge, (e.gain if "gain" in e else p.pi_ge.gain[q])
        if e.checkEF:
            f = self.f_ef
            if "gain" not in e:
                gain = p.pi_ef.gain[q]
        length = float(e.length_placeholder)
        self.has_test = self.us2cycles(length, gen_ch=qch) > 0
        ptype = e.pulse_type.lower()
        if not self.has_test:
            return
        if ptype == "gauss":
            self.add_pulse(ch=qch, name="pi_test", style="arb", envelope=self._gauss_env(qch, length, 4), freq=f,
                           phase=0, gain=self.g(gain, qch))
        elif ptype == "const":
            self.add_pulse(ch=qch, name="pi_test", style="const", freq=f, phase=0, gain=self.g(gain, qch),
                           length=length)
        else:
            raise ValueError(f"pulse_type {e.pulse_type!r}: v1 plays the 'pi_test' waveform it adds only for 'gauss'")

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        if e.checkEF and e.pulse_ge:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto(5 / HW.V1_TPROC_MHZ)                         # v1 sync_all(5)
        if self.has_test:
            for _ in range(int(e.repeat_time)):
                self.pulse(ch=qch, name="pi_test", t=0)
                self.delay_auto()
        self.delay_auto(0.05)
        if e.checkEF:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
        self.delay_auto()
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class LengthRabiExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        lengths = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = LengthRabiProgram(soccfg=self.soccfg, cfg=self.cfg)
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
