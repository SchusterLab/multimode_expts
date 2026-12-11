"""Small-chi calibration (out-and-back displacements with a swept return phase) on tProc v2. v1:
experiments/qubit_cavity/small_chi_calibration.py (analyze, display, save_data inherited: v1's analyze() only saves
the data, display() prints "Not working").

Ported: OutBackMeasurementProgram, OutBackMeasurementExperiment. One program per return phase (a Python loop in
acquire(): phase_start + phase_step * k for k < phase_expts, deg), as v1.

Sequence per shot (as v1): [pulse_ge: ge pi, then device.manipulate.cycles_add_to_Q v1 tProc cycles]; displace_number x
[displacement (phase 0, gain displace_gain), wait tp us, displacement (phase phase_placeholder, gain displace_gain),
sync]; 50 ns; readout 1; wait_time_r us after the end of the readout; 50 ns; ge pi; 50 ns; readout 2; relax_delay. The
displacements are 4-sigma Gaussians on the manipulate line at device.manipulate.f_ge[0] (cavity_name 0) or f_ge[1]
(any other cavity_name). The pulse between the reads is named pi_middle_qubit in v1 but plays the pi_ge sigma and
gain (v1, kept; the pi_ge_middle lines are commented out there).

Data as v1: per phase, avgi/avgq (1, 2) (readout channel, read), i0/q0 (2, reps) (read, shot; the last round); i1/q1
stay empty.

v1 behaviour kept although it looks wrong (flag to change it):
  * v1 converted expt.displace_sigma with us2cycles(t) without gen_ch (tProc cycles, 430.08 MHz) and gave it to the
    manipulate generator (399.36 MHz): the played sigma was round(t * 430.08) / 399.36 us, 7.7% long. The port plays
    v1's sigma unless `expt.small_chi_v1_sigma_clock=False` (then displace_sigma us). Fix on `main` first.

Other deviations from v1:
  * device.qubit.pulses.pi_ge_middle is read in every run, as v1 (unused); the BF5 config has none, so v1 failed with an
    AttributeError: here a ValueError says so. Likewise device.manipulate.cycles_add_to_Q with pulse_ge.
  * v1 was a plain AveragerProgram (no phase reset, only the readout and qubit lines declared, the manipulate line
    played undeclared); here the base declares every line and plays its readout.
  * The number of triggers of the compiled program must be 2, else acquire raises.
  * v1's 200-cycle sync after initialize is 200 / 430.08 MHz; waits in us.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.qubit_cavity.small_chi_calibration import OutBackMeasurementExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads
from mmlab.experiments.qubit_cavity.ecd import v1_cycles
from mmlab.experiments.qubit_cavity.non_demolution_readout import pi_ge_middle, two_read_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200)


def cycles_add_to_q_us(cfg) -> float:
    c = cfg.device.manipulate.get("cycles_add_to_Q")
    if c is None:
        raise ValueError("device.manipulate.cycles_add_to_Q is not in the config (v1 failed here too)")
    return int(c[0] if isinstance(c, (list, tuple)) else c) / HW.V1_TPROC_MHZ


class OutBackMeasurementProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        self.MM_base_initialize()
        q = self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        if mch is None:
            self._unmapped("manipulate_in")
        pi_ge_middle(cfg, q)                                  # v1 read it (unused)
        p = cfg.device.qubit.pulses
        f_ge = float(cfg.device.qubit.f_ge[q])
        pi_env = self._gauss_env(qch, float(p.pi_ge.sigma[q]), 4)
        self.add_pulse(ch=qch, name="pi_qubit", style="arb", envelope=pi_env, freq=f_ge, phase=0,
                       gain=self.g(p.pi_ge.gain[q], qch))
        self.add_pulse(ch=qch, name="pi_middle_qubit", style="arb", envelope=pi_env, freq=f_ge, phase=0,
                       gain=self.g(p.pi_ge.gain[q], qch))
        if e.get("small_chi_v1_sigma_clock", True):
            sigma = self.cycles2us(v1_cycles(e.displace_sigma), gen_ch=mch)
        else:
            sigma = float(e.displace_sigma)
        self.displace_sigma_us = sigma
        f_cav = float(cfg.device.manipulate.f_ge[0 if e.cavity_name == 0 else 1])
        env = self._gauss_env(mch, sigma, 4)
        gain = self.g(int(e.displace_gain), mch)
        self.add_pulse(ch=mch, name="disp_out", style="arb", envelope=env, freq=f_cav, phase=0, gain=gain)
        self.add_pulse(ch=mch, name="disp_back", style="arb", envelope=env, freq=f_cav,
                       phase=float(e.phase_placeholder) % 360, gain=gain)
        self.wait_q_us = cycles_add_to_q_us(cfg) if e.pulse_ge else 0.0
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        if e.pulse_ge:
            self.pulse(ch=qch, name="pi_qubit", t=0)
            self.delay_auto(self.wait_q_us)
        for _ in range(int(e.displace_number)):
            self.pulse(ch=mch, name="disp_out", t=0)
            self.delay_auto(float(e.tp))
            self.pulse(ch=mch, name="disp_back", t=0)
            self.delay_auto()
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(e.wait_time_r))
        self.delay_auto(0.05)
        self.pulse(ch=qch, name="pi_middle_qubit", t=0)
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class OutBackMeasurementExperiment(_V1Experiment):
    def acquire(self, progress=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        phi_list = e["phase_start"] + e["phase_step"] * np.arange(e["phase_expts"])
        data = {"xpts": [], "avgi": [], "avgq": [], "i0": [], "i1": [], "q0": [], "q1": []}
        e.readout_no_placeholder = 2
        for phase in tqdm(phi_list, disable=not progress):
            e.phase_placeholder = phase
            prog = OutBackMeasurementProgram(soccfg=self.soccfg, cfg=self.cfg)
            check_reads(prog, 2)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            data["xpts"].append(phase)
            data["avgi"].append(np.array(avgi))
            data["avgq"].append(np.array(avgq))
            i0, q0 = two_read_shots(prog, e.reps)
            data["i0"].append(i0)
            data["q0"].append(q0)
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
