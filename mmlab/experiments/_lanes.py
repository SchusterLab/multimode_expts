"""Readout-lane helpers shared by the Wigner, tomography and dual-rail ports.

check_reads: v1 passed `readouts_per_experiment` to acquire() and trusted it; v2 counts the triggers of the compiled
program. A port that computes v1's read count checks it against the program here, so a wrong count fails instead of
misreading the lanes.

flat_shots: v1 programs' di_buf / dq_buf (last round only), divided by the readout length: every read of every shot in
time order (shot 0 read 0, shot 0 read 1, ...). v2 AveragerProgramV2 without loops gives (reps, reads); with one loop
(reps, n, reads), which v1 (RAverager) stored as (n, reps, reads): `v1_order=True` swaps to that.
"""
from __future__ import annotations

import numpy as np


def check_reads(prog, read_num: int):
    trigs = [ro["trigs"] for ro in prog.ro_chs.values()]
    if trigs != [int(read_num)]:
        raise RuntimeError(f"{type(prog).__name__} triggers {trigs} readouts per shot, v1's count is {read_num}: "
                           "the lanes would be misread")


def flat_shots(prog, v1_order: bool = False):
    from mmlab.base import MMProgramV2
    i, q = MMProgramV2.collect_shots(prog)          # the base's (*loops incl. reps, reads), whatever the port overrides
    if v1_order and i.ndim == 3:
        i, q = np.swapaxes(i, 0, 1), np.swapaxes(q, 0, 1)
    return np.ascontiguousarray(i).ravel(), np.ascontiguousarray(q).ravel()
