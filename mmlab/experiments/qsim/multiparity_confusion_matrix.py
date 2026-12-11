"""Multiparity confusion matrix (Fock 0..3 in M1) on tProc v2. v1: experiments/qsim/multiparity_confusion_matrix.py.

v1's MultiParityConfusionMatrixExperiment unchanged (acquire: sweep init_man_fock_state over '0'..'3' and check the
readout settings, then the driver; shape_data, analyze, display), on the v2 QsimExperiment driver: the template
QsimProgram prepares the Fock state (prep_man_fock_state) and reads it with the v2 multi_parity_readout.
check_multiparity_readout_paramter (v1's spelling) is re-exported.

Deviations from v1: those of mmlab/experiments/qsim/qsim_base.py (the multiparity readout's second pi/2 phase is
chosen at run time by a waveform-memory copy; feedback timing). The heralded calibration is
mmlab/experiments/qsim/fock_prep_herald.py HeraldedConfusionMatrixExperiment.
"""
from __future__ import annotations

from experiments.qsim import multiparity_confusion_matrix as _v1
from experiments.qsim.multiparity_confusion_matrix import (  # noqa: F401  (v1's)
    check_multiparity_readout_paramter,
)
from mmlab.experiments.qsim.qsim_base import QsimExperiment


class MultiParityConfusionMatrixExperiment(_v1.MultiParityConfusionMatrixExperiment, QsimExperiment):
    """v1's calibration job; its acquire calls the v2 driver."""
