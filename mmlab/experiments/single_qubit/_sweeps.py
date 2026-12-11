"""Helpers shared by the T1 / Ramsey / echo / error-amplification ports (candidates for mmlab/base.py).

wait_sweep: a swept wait for `self.delay(...)`. v1 rounded the step to the nearest clock cycle (us2cycles) and added it
to a register; qick 0.2.450 truncates span/(n-1) instead, which on the 399.36 MHz v2 tProc shortens e.g. a 0.2 us step
from 79.87 to 79 cycles (-1.1 %). The step is snapped here to the nearest v2 cycle (2.504 ns) as v1 did on its clock, so
the sweep compiles to exactly that step. A step below half a cycle would not advance; v1 only warned
(warn_step_subcycle), here it is an error.

v1_shot_order: AveragerProgramV2 runs reps outermost, (reps, expts, reads); v1 RAveragerProgram ran expts outermost
and its di_buf was flat in (expts, reps, reads) order, which the v1 shot analysis (fit_display_classes) reshapes.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D


def wait_sweep(prog, loop: str, start_us: float, step_us: float, n: int):
    f = 1.0 / prog.cycles2us(1)
    c = int(np.round(step_us * f))
    if n > 1 and c == 0:
        raise ValueError(f"{loop} step {step_us * 1e3:.3f} ns is below half a tProc cycle ({1e3 / f:.3f} ns): the wait "
                         "would not advance (v1 warn_step_subcycle)")
    return QickSweep1D(loop, start_us, start_us + c * (n - 1) / f)


def v1_shot_order(x):
    """(reps, expts, reads) -> flat in v1 (expts, reps, reads) order."""
    return np.ascontiguousarray(np.swapaxes(x, 0, 1)).ravel()


def v1_sync_us(t_us: float) -> float:
    """A v1 `sync_all(us2cycles(t))` wait in us: t rounded to whole v1 tProc cycles (430.08 MHz), as v1 played it."""
    from mmlab.hw import V1_TPROC_MHZ
    return int(np.round(float(t_us) * V1_TPROC_MHZ)) / V1_TPROC_MHZ
