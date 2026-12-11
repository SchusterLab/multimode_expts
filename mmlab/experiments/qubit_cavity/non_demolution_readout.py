"""Repeated-readout (demolition) test on tProc v2. v1: experiments/qubit_cavity/non_demolution_readout.py (analyze,
display, save_data inherited: v1's analyze() only saves the data, display() prints "Not working").

Ported: DemolutionMeasurementProgram, DemolutionMeasurementExperiment. One program per wait time (a Python loop in
acquire(): time_start + time_step * k for k < time_expts, us), as v1.

Sequence per shot (as v1): ge pi/2 (hpi_ge sigma and gain, f_ge, phase 0), 0.2 us, readout 1, then `time_placeholder`
us after the end of the readout, 50 ns, [pi_pulse: ge pi with device.qubit.pulses.pi_ge_middle (sigma, gain), 50 ns],
readout 2, relax_delay.

Data as v1: per wait time, avgi/avgq (1, 2) (readout channel, read), i0/q0 (2, reps) (read, shot; the last round);
i1/q1 stay empty, as v1.

Deviations from v1:
  * device.qubit.pulses.pi_ge_middle is read in every run, as v1 (v1 read it in initialize() even without pi_pulse);
    the BF5 config has none, so v1 failed with an AttributeError: here a ValueError says so.
  * v1 was a plain AveragerProgram (no phase reset, only the readout and qubit lines declared); here the base declares
    every line and plays its readout (readout length without v1's +1 ADC cycle).
  * The number of triggers of the compiled program must be 2, else acquire raises (v1 trusted
    readouts_per_experiment).
  * v1's 200-cycle sync after initialize is 200 / 430.08 MHz; waits in us (v1 tProc grid 2.325 ns, v2 2.504 ns).
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.qubit_cavity.non_demolution_readout import DemolutionMeasurementExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads, flat_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200)


def pi_ge_middle(cfg, q):
    p = cfg.device.qubit.pulses
    if "pi_ge_middle" not in p:
        raise ValueError("device.qubit.pulses.pi_ge_middle (sigma, gain) is not in the config; v1 read it in every run "
                         "and failed without it")
    return float(p.pi_ge_middle.sigma[q]), p.pi_ge_middle.gain[q]


def two_read_shots(prog, reps):
    """v1 collect_shots of a two-read AveragerProgram: (2, reps), read by shot (last round)."""
    i, q = flat_shots(prog)
    return i.reshape(int(reps), 2).T, q.reshape(int(reps), 2).T


class DemolutionMeasurementProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        q = self.qubits[0]
        qch = self._ch(self.qubit_chs)
        p = cfg.device.qubit.pulses
        f_ge = float(cfg.device.qubit.f_ge[q])
        mid_sigma, mid_gain = pi_ge_middle(cfg, q)
        self.add_pulse(ch=qch, name="hpi_qubit", style="arb", envelope=self._gauss_env(qch, float(p.hpi_ge.sigma[q]), 4),
                       freq=f_ge, phase=0, gain=self.g(p.hpi_ge.gain[q], qch))
        self.add_pulse(ch=qch, name="pi_middle_qubit", style="arb", envelope=self._gauss_env(qch, mid_sigma, 4),
                       freq=f_ge, phase=0, gain=self.g(mid_gain, qch))
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        qch = self._ch(self.qubit_chs)
        self.pulse(ch=qch, name="hpi_qubit", t=0)
        self.delay_auto(0.2)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(e.time_placeholder))
        self.delay_auto(0.05)
        if e.pi_pulse:
            self.pulse(ch=qch, name="pi_middle_qubit", t=0)
            self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class DemolutionMeasurementExperiment(_V1Experiment):
    def acquire(self, progress=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        waiting_list = e["time_start"] + e["time_step"] * np.arange(e["time_expts"])
        data = {"xpts": [], "avgi": [], "avgq": [], "i0": [], "i1": [], "q0": [], "q1": []}
        e.readout_no_placeholder = 2
        for t in tqdm(waiting_list, disable=not progress):
            e.time_placeholder = t
            prog = DemolutionMeasurementProgram(soccfg=self.soccfg, cfg=self.cfg)
            check_reads(prog, 2)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            data["xpts"].append(t)
            data["avgi"].append(np.array(avgi))
            data["avgq"].append(np.array(avgq))
            i0, q0 = two_read_shots(prog, e.reps)
            data["i0"].append(i0)
            data["q0"].append(q0)
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
