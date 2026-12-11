"""Qsim Wigner tomography on tProc v2. v1: experiments/qsim/qsim_base_wigner.py (QsimWignerExperiment).

v1's class runs no program of its own: its acquire sets readout='wigner' (and the pulse_correction, parity_fast,
active_reset defaults) and calls the driver, whose sweep axes it extends with the displacements (alpha_list or
displacement_path) and the parity phase (180, then 0 with pulse_correction); shape_data, analyze_wigner(_temp),
display and save_data read the result. Here that class sits on the v2 QsimExperiment driver, so every point is a v2
QsimProgram: the template's 'wigner' readout (displace_man: a 4-sigma Gaussian on the manipulate line, then
play_parity_pulse), as mmlab/experiments/qsim/qsim_base.py.

Deviations from v1: those of qsim_base.py (displacement gain int(|alpha| / gain_to_alpha) DAC units and phase as v1;
the displacement and the first parity pi/2 start together as in v1; shot order as v1). The program must be
QsimProgram or a v2 subclass with displace_man (QsimRProgram refuses the 'wigner' readout, as v1 failed there).
"""
from __future__ import annotations

from experiments.qsim import qsim_base_wigner as _v1
from mmlab.experiments.qsim.qsim_base import QsimExperiment


class QsimWignerExperiment(_v1.QsimWignerExperiment, QsimExperiment):
    """v1's Wigner sweep, analysis and display on the v2 driver."""
