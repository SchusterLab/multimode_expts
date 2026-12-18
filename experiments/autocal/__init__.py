"""Automated calibration, v1 steps: the storage swap phase (and _floquet, _walk). The readout, qubit, ladder and
manipulate phases are node graphs on the new core (mmlab/calib, docs/labdev/nodes.md; readout and qubit since 12-17,
ladder and manipulate since 12-18); mmlab.autocal runs them first.

The steps reproduce the notebooks' settings and order, with a fit-quality check before every config change and a stop
at the first failed check. Design and usage: docs/autocal.md.

Module names start with '_' on purpose: ``import experiments`` imports every module of every subpackage and
copies its classes into the ``experiments`` namespace; it skips names that start with '_'.
"""
from experiments.autocal import _storage
from experiments.autocal._core import AutocalRun, AutocalStop, Change, Outcome, Override, Phase, Step, supervise


def default_phases(station, storage_mode=4):
    """The v1 phases after the node graphs: storage (M1-S<storage_mode> swap; an int or a list)."""
    return _storage.phases(mode=storage_mode)


__all__ = ['AutocalRun', 'AutocalStop', 'Change', 'Outcome', 'Override', 'Phase', 'Step', 'default_phases', 'supervise']
