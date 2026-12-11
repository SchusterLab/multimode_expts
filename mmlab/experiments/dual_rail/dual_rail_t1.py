"""Dual-rail T1 on tProc v2. v1: experiments/dual_rail/dual_rail_t1.py (analyze, display, save_data, the shot index and
binning helpers inherited).

Per shot, as v1: phase reset, [active reset], state prep (prep_dual_rail_state), [state-prep post-selection readout],
n_checks x (wait, swap S_swap -> M, joint parity + readout + conditional ge pi, swap back), wait, measure_dual_rail
(final_sync). Every wait is (start + step * k) / (n_checks + 1): one hardware loop "wait" (expts points). One program
per state, as v1; i0_<state> / q0_<state> are (expts, reps * read_num) as v1 (reads within a shot innermost), last round.

Deviations from v1, and v1 behaviour kept although it looks wrong
* The wait step (step / (n_checks + 1)) is snapped to the v2 tProc cycle (2.504 ns; v1 2.325 ns); xpts stay the
  nominal start + step * k, as v1. A step under half a cycle raises (v1 played a frozen wait).
* Joint parity and slow-pi readouts are mmlab/base.py's (see their docstrings: the JP readout starts with the second
  pi/2, as v1). jp_overhead is v1's estimate (MM_base.get_total_time / get_jp_measurement_duration), not the v2 timeline.
* Kept from v1: the shots are the last round only; v1's reshape (rounds, expts, reps, reads) worked for rounds = 1
  only, and so does this one (ValueError otherwise).
* The number of triggers of the compiled program must equal v1's _calculate_read_num, else acquire raises.
No v1 length-clock bug: v1 converted the waits with the tProc clock (us2cycles without gen_ch) and slept on it.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.dual_rail.dual_rail_t1 import DualRailT1Experiment as _V1Experiment
from experiments.dual_rail.dual_rail_t1 import DualRailT1Program as _V1Program
from experiments.MM_base import MM_base
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads, flat_shots
from mmlab.experiments.single_qubit._sweeps import wait_sweep

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ


def v1_sweep_shots(prog, read_num):
    """v1 RAverager collect_shots: (expts, rounds * reps * read_num) from a buffer of the last round."""
    e = prog.cfg.expt
    total = e.reps * e.get("rounds", 1)
    i, q = flat_shots(prog, v1_order=True)
    return i.reshape((e.expts, total * read_num)), q.reshape((e.expts, total * read_num)), read_num


class DualRailT1Program(MMProgramV2):
    _pre_selection_filtering = True
    _calculate_read_num = _V1Program._calculate_read_num

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        man = e.manipulate
        self.stor_name_swap = f"M{man}-S{e.storage_swap}"
        self.stor_name_parity = f"M{man}-S{e.storage_parity}"
        self.stor_pair_name = f"M{man}-S{e.storage_parity}"
        self.swap_pulse = self.get_prepulse_creator([["storage", self.stor_name_swap, "pi", 0]]).pulse.tolist()
        self.state_start = e.get("state_start", "00")
        seq = self.prep_dual_rail_state(self.state_start, self.stor_name_swap, self.stor_name_parity)
        self.state_prep_pulse = self.get_prepulse_creator(seq).pulse.tolist() if seq is not None else None
        self.n_active_checks = int(e.get("n_active_checks", 0))
        self.n_wait_segments = self.n_active_checks + 1
        n = int(e.expts)
        self.add_loop("wait", n)
        self.wait = wait_sweep(self, "wait", float(e.start) / self.n_wait_segments,
                               float(e.step) / self.n_wait_segments, n)
        self.delay_auto(INIT_SYNC_US)

    def _wait(self):
        self.delay_auto()                                   # v1 sync_all(); sync(r_wait); sync_all()
        self.delay(self.wait)
        self.delay_auto()

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if self.state_prep_pulse is not None:
            self.custom_pulse(cfg, self.state_prep_pulse, prefix="state_prep_")
        if e.get("state_prep_postselect", False):
            self.post_selection_measure(parity=e.get("state_prep_ps_parity", False), man_idx=e.manipulate,
                                        parity_fast=e.get("parity_fast", False), prefix="state_prep_ps")
        for k in range(self.n_active_checks):
            self._wait()
            self.custom_pulse(cfg, self.swap_pulse, prefix="jp_swap_in_")
            self.joint_parity_active_reset(stor_pair_name=self.stor_pair_name, name=f"jp_{k}",
                                           register_label=f"jp_label_{k}", second_phase=0,
                                           fast=e.get("parity_fast", False))
            self.custom_pulse(cfg, self.swap_pulse, prefix="jp_swap_out_")
        self._wait()
        self.measure_dual_rail(storage_idx=(e.storage_swap, e.storage_parity),
                               measure_parity=e.get("measure_parity", True),
                               reset_before=e.get("reset_before_dual_rail", False),
                               reset_after=e.get("reset_after_dual_rail", False),
                               man_idx=e.manipulate, final_sync=True)

    def collect_shots(self):
        return v1_sweep_shots(self, self._calculate_read_num())


class DualRailT1Experiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        states = e.get("state_start", "00")
        states = [states] if isinstance(states, str) else states
        n_checks = int(e.get("n_checks", 0))
        start, step, expts = e.start, e.step, e.expts
        times = np.array([start + i * step for i in range(expts)])
        data = {"xpts": times, "states": np.array(states, dtype="S4"), "n_checks": n_checks,
                "threshold": self.cfg.device.readout.threshold[0], "reps": e.reps, "rounds": e.get("rounds", 1),
                "step": step}
        print(f"Dual Rail T1: {expts} time points from {start} to {times[-1]} us, step={step} us, {n_checks} JP checks")
        if n_checks > 0:
            e.n_active_checks = n_checks
        try:
            for state in tqdm(states, desc="States", disable=not progress):
                e.state_start = state
                prog = DualRailT1Program(soccfg=self.soccfg, cfg=self.cfg)
                read_num = prog._calculate_read_num()
                check_reads(prog, read_num)
                if n_checks > 0 and "jp_overhead" not in data:
                    swap = prog.get_total_time(np.array(prog.swap_pulse, dtype=object))
                    jp = prog.get_jp_measurement_duration(prog.stor_pair_name, fast=e.get("parity_fast", False))
                    data["jp_overhead"] = 2 * swap + jp
                prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
                i0, q0, _ = prog.collect_shots()
                data[f"i0_{state}"], data[f"q0_{state}"], data[f"read_num_{state}"] = i0, q0, read_num
                self.prog = prog
        finally:
            if n_checks > 0:
                e.pop("n_active_checks", None)
        self.data = data
        return data
