"""Active-reset single-shot test on tProc v2. v1: experiments/single_qubit/active_reset_single_shot.py (v1 defines no
analyze/display; `hist` is v1's and is re-exported).

Sequence as v1: phase reset, sync, [prepulse: v1's own pulse loop with its line codes 1 flux_low, 2 qubit, 3 flux_high,
4 manipulate, 5 sideband, 6 storage], [active reset: readout, readout end + 2 us, ge pi (pi_ge) if I >=
expt.threshold, 50 ns], 50 ns, readout, relax_delay. The acquire() runs the program `num_programs` times (v1: 1000,
hard-coded) and returns I, Q (one row of shots per run: every read of every rep, in time order) and res.

Deviations:
  * res: v1 read tProc data memory address 11, where the program had written the I value it compared with the
    threshold (the last shot's reset readout, accumulated, not normalised). The v2 program does not write data memory;
    res is the same number taken from the readout buffer (the last rep's first read, I, accumulated).
  * num_programs: expt.num_programs, default 1000 (v1 hard-coded 1000).
  * The branch waits for the readout data (0.1 us, v1's wait_all) before reading it and compares with
    int(threshold * readout length in readout cycles) without v1's +1 cycle (window and threshold both lose it).
    The v1 wait_all() after the label (an execution pause, not a time shift) is not reproduced.
  * The program declares every line (MM_base_initialize; v1 declared only readout and qubit and still pulsed the
    others for the phase reset); the phase reset is the base's (10 v2 cycles).
  * v1 reduced the per-qubit lists of device.readout / device.qubit / hw.soc to scalars; the v2 base indexes the
    lists itself, so the cfg is left as it is.
"""
from __future__ import annotations

import numpy as np

from experiments.single_qubit.active_reset_single_shot import HistogramActiveResetExperiment as _V1Experiment
from experiments.single_qubit.active_reset_single_shot import hist  # noqa: F401  (v1 module API)
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._coded_pulses import ACTIVE_RESET_SS_CODES, play_coded_table, v1_threshold_branch


class HistogramActiveResetProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        self.delay_auto(200 / HW.V1_TPROC_MHZ)                        # v1 sync_all(200)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        self.reset_and_sync()
        self.delay_auto()
        if e.prepulse:
            play_coded_table(self, e.pre_sweep_pulse, ACTIVE_RESET_SS_CODES, "pre_")
        if e.active_reset:
            label = self._name("LABEL_1")
            self._readout(q)
            v1_threshold_branch(self, float(e.threshold), label)
            self.pulse(ch=self._ch(self.qubit_chs), name="pi_qubit_ge", t=0)
            self.label(label)
            self.delay_auto(0.05)
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))

    def collect_shots(self, ro: int = 0):
        """v1 layout: flat arrays, every read of every rep in time order."""
        i, q = super().collect_shots(ro)
        return i.reshape(-1), q.reshape(-1)


class HistogramActiveResetExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        i_list, q_list, res_list = [], [], []
        for _ in range(int(e.get("num_programs", 1000))):
            prog = HistogramActiveResetProgram(soccfg=self.soccfg, cfg=self.cfg)
            prog.acquire_iq(self.im[self.cfg.aliases.soc])
            res_list.append(np.int32(prog.get_raw()[0][-1, 0, 0]))
            i, q = prog.collect_shots()
            i_list.append(i)
            q_list.append(q)
            self.prog = prog
        self.data = dict(I=np.array(i_list), Q=np.array(q_list), res=np.array(res_list))
        return self.data
