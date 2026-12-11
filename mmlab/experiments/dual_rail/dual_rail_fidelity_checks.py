"""Dual-rail fidelity vs joint-parity checks on tProc v2. v1: experiments/dual_rail/dual_rail_fidelity_checks.py
(acquire's loops, analyze, display, save_data, build_fidelity_pulse_sequence, STATE_CONFIG are v1's).

v1's Experiment runs DualRailSandboxV2Program per (state, n_checks) point, JP mode then idle baseline. Here the two
methods that build and run that program are overridden to use the v2 port (mmlab dual_rail_sandbox_v2); the loops
and the data layout (i0_<state>_n<N> (1, reps * read_num), shot by shot, last round) are v1's.

Deviations from v1: those of the sandbox v2 port (its module docstring). The idle baseline's wait is v1's estimate of a
check's duration (MM_base.get_total_time / get_jp_measurement_duration, v1 timings), not the v2 timeline; kept.
"""
from __future__ import annotations

import numpy as np

from slab import AttrDict
from experiments.dual_rail.dual_rail_fidelity_checks import (  # noqa: F401  (v1's, re-exported)
    STATE_CONFIG,
    DualRailFidelityChecksExperiment as _V1Experiment,
    build_fidelity_pulse_sequence,
)
from mmlab.experiments.dual_rail.dual_rail_sandbox_v2 import DualRailSandboxV2Program, run_sandbox_v2


class DualRailFidelityChecksExperiment(_V1Experiment):
    def _run_single_point(self, cfg, s_swap, s_parity, man, state, pulse_seq, progress=False):
        e = cfg.expt
        sandbox = dict(
            qubits=e.qubits, reps=e.reps, rounds=e.get("rounds", 1), manipulate=man,
            storage_swap=[s_swap], storage_parity=[s_parity], state_start=[state], pulse_sequence=pulse_seq,
            measure_pairs=[0],
            active_reset=e.get("active_reset", False), ef_reset=e.get("ef_reset", True),
            man_reset=e.get("man_reset", True), storage_reset=e.get("storage_reset", True),
            coupler_reset=e.get("coupler_reset", False), pre_selection_reset=e.get("pre_selection_reset", False),
            use_qubit_man_reset=e.get("use_qubit_man_reset", False),
            pre_selection_parity=e.get("pre_selection_parity", False),
            state_prep_postselect=e.get("state_prep_postselect", False),
            state_prep_ps_parity=e.get("state_prep_ps_parity", False), parity_fast=e.get("parity_fast", False),
            measure_parity=e.get("measure_parity", True), phase_tracking=e.get("phase_tracking", True),
            reset_before_dual_rail=e.get("reset_before_dual_rail", False),
            reset_after_dual_rail=e.get("reset_after_dual_rail", False),
        )
        orig = cfg.expt
        cfg.expt = AttrDict(sandbox)
        try:
            _, _, _, i0, q0, read_num = run_sandbox_v2(self, cfg, progress)
        finally:
            cfg.expt = orig
        return i0, q0, read_num

    def _compute_jp_overhead(self, cfg, s_swap, s_parity):
        dummy = dict(qubits=cfg.expt.qubits, reps=1, rounds=1, manipulate=cfg.expt.manipulate,
                     storage_swap=[s_swap], storage_parity=[s_parity], state_start=["0"],
                     pulse_sequence=[("joint_parity", 0), ("joint_parity", 0)], measure_pairs=[0], active_reset=False,
                     parity_fast=cfg.expt.get("parity_fast", False), measure_parity=cfg.expt.get("measure_parity", True),
                     phase_tracking=cfg.expt.get("phase_tracking", True))
        orig = cfg.expt
        cfg.expt = AttrDict(dummy)
        try:
            prog = DualRailSandboxV2Program(soccfg=self.soccfg, cfg=cfg)
            swap = prog.get_total_time(np.array(prog._get_swap_pulse(0), dtype=object))
            jp = prog.get_jp_measurement_duration(prog.compiled_ops[0]["stor_pair_name"],
                                                  fast=cfg.expt.get("parity_fast", False))
        finally:
            cfg.expt = orig
        return 2 * swap + jp
