"""v1 lengths written in the wrong clock, reproduced on tProc v2 (used by the small qsim ports).

v1 programs that wrote a pulse length as `us2cycles(t)` without gen_ch got tProc cycles (430.08 MHz) in the
generator's length register, which counts generator cycles (399.36 MHz on gens 0-3): the played pulse was
round(t * 430.08) / 399.36 us, 7.7% longer than t. The ports that do this play v1's length by default and say so in
their docstrings; the same fix as for Ramsey applies (fix on `main` first, then flip the v2 default).
"""
from __future__ import annotations

import numpy as np

from mmlab import hw as HW


def v1_tproc_cycles(t_us: float) -> int:
    """v1 us2cycles(t) without gen_ch: tProc cycles, rounded."""
    return int(np.round(float(t_us) * HW.V1_TPROC_MHZ))


def v1_length_on_gen_us(prog, t_us: float, ch: int, v1_clock: bool = True) -> float:
    """Pulse length (us) on gen `ch` as v1 played `length=us2cycles(t_us)` (no gen_ch); t_us itself if not v1_clock."""
    if not v1_clock:
        return float(t_us)
    return prog.cycles2us(v1_tproc_cycles(t_us), gen_ch=ch)
