"""Out-and-back (displace, detuned cavity drive, parity) on tProc v2. v1: experiments/qubit_cavity/out_and_back.py
(analyze, display, save_data inherited).

Ported: OutAndBackProgram, OutAndBackExperiment. One program per drive length (a Python loop in acquire(): start +
step * k for k < expts, us), as v1.

Sequence per shot (as v1, `manipulate` = m): displacement on the manipulate line (4-sigma Gaussian, sigma displace[0]
us, device.manipulate.f_ge[m-1], phase 0, gain int(displace[1] / gain_to_alpha[m-1])); sync; [length_placeholder > 0:
flat_top on the manipulate line at f_ge[m-1] + ramp[1] MHz, Gaussian ramps of sigma ramp[0], plateau
length_placeholder, phase 0, gain int(freq_to_alpha[m-1] / gain_to_alpha[m-1] * ramp[1] * displace[1]); sync];
[parity_meas: ge pi/2 (phase 0), sync, wait |pi / device.QM.chi_shift_matrix[0][1]| us, ge pi/2 (phase 180), 50 ns];
readout (no sync before it without parity_meas, as v1); relax_delay.

v1 behaviour kept although it looks wrong (flag to change it):
  * v1 converted the flat-top plateau (length_placeholder) and its ramp sigma (ramp[0]) with us2cycles(t) without
    gen_ch (tProc cycles, 430.08 MHz) and wrote them to the manipulate generator (399.36 MHz): both played 7.7% long.
    The port plays v1's lengths unless `expt.oab_v1_length_clock=False`. Fix on `main` first. (The displacement sigma
    used the generator clock in v1: no change.)

Other deviations from v1:
  * v1 read device.QM.pulses.f0g1 in initialize() and never played it (the f0-g1 prepulse is commented out); the BF5
    config has no device.QM, so v1 always failed there. The port does not read it.
  * parity_meas needs device.QM.chi_shift_matrix (v1 read it there too; the BF5 config has none): ValueError naming it.
    It also needs device.qubit.pulses.pi_ge.type 'gauss' (v1 only built the pi/2 waveform then): ValueError otherwise.
  * normalize=True raises NotImplementedError (v1 normalize_calib runs v1 programs); experiment_config.yml sets it True.
  * v1 printed the ramp gain in every program; the port does not.
  * v1 acquire() reduced the config lists to the qubit's scalars; the v2 base indexes the lists itself.
  * v1 was a plain AveragerProgram (no phase reset, the manipulate line undeclared); here the base declares every line
    and plays its readout. v1's 200-cycle sync after initialize is 200 / 430.08 MHz.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.qubit_cavity.out_and_back import OutAndBackExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.qubit_cavity.ecd import v1_cycles

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200)


class OutAndBackProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        q = self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        if mch is None:
            self._unmapped("manipulate_in")
        man, k = cfg.device.manipulate, int(e.manipulate) - 1
        f_cav = float(man.f_ge[k])
        self.add_pulse(ch=mch, name="displace", style="arb", envelope=self._gauss_env(mch, float(e.displace[0]), 4),
                       freq=f_cav, phase=0, gain=self.g(int(e.displace[1] / man.gain_to_alpha[k]), mch))
        if float(e.length_placeholder) > 0:
            v1_clock = e.get("oab_v1_length_clock", True)
            on_gen = (lambda t: self.cycles2us(v1_cycles(t), gen_ch=mch)) if v1_clock else float
            ramp_gain = int(man.freq_to_alpha[k] / man.gain_to_alpha[k] * e.ramp[1] * e.displace[1])
            self.add_pulse(ch=mch, name="man_wait", style="flat_top",
                           envelope=self._gauss_env(mch, on_gen(e.ramp[0]), 4), freq=f_cav + float(e.ramp[1]),
                           phase=0, gain=self.g(ramp_gain, mch), length=on_gen(e.length_placeholder))
        if e.parity_meas:
            pi_ge = cfg.device.qubit.pulses.pi_ge
            ptype = pi_ge.type[q] if isinstance(pi_ge.type, (list, tuple)) else pi_ge.type
            if str(ptype).lower() != "gauss":
                raise ValueError(f"parity_meas needs device.qubit.pulses.pi_ge.type 'gauss' (v1 built the pi/2 "
                                 f"waveform only then), not {ptype!r}")
            qm = cfg.device.get("QM")
            if qm is None or "chi_shift_matrix" not in qm:
                raise ValueError("parity_meas needs device.QM.chi_shift_matrix, which this config does not have "
                                 "(v1 read it too)")
            self.parity_wait_us = float(np.abs(np.pi / qm.chi_shift_matrix[0][1]))
            hpi = cfg.device.qubit.pulses.hpi_ge
            env = self._gauss_env(qch, float(hpi.sigma[q]), 4)
            f_ge = float(cfg.device.qubit.f_ge[q])
            for name, ph in (("parity_hpi_0", 0), ("parity_hpi_180", 180)):
                self.add_pulse(ch=qch, name=name, style="arb", envelope=env, freq=f_ge, phase=ph,
                               gain=self.g(hpi.gain[q], qch))
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        self.pulse(ch=mch, name="displace", t=0)
        self.delay_auto()
        if float(e.length_placeholder) > 0:
            self.pulse(ch=mch, name="man_wait", t=0)
            self.delay_auto()
        if e.parity_meas:
            self.pulse(ch=qch, name="parity_hpi_0", t=0)
            self.delay_auto()
            self.delay_auto(self.parity_wait_us)
            self.pulse(ch=qch, name="parity_hpi_180", t=0)
            self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class OutAndBackExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        lengths = e["start"] + e["step"] * np.arange(e["expts"])
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = OutAndBackProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["xpts"].append(length)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
