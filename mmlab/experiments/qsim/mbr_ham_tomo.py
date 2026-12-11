"""MBR Hamiltonian tomography over v2 orthogonality parts. v1: experiments/qsim/mbr_ham_tomo.py.

v1's MBRHamTomoExperiment is built from saved MBROrthogonalityExperiment parts (from_parts; acquire raises, as v1).
Here its child_class is the v2 MBROrthogonalityExperiment (mmlab/experiments/qsim/mbr_orthogonality.py), so the parts
are v2 ones; from_manifest loads the parts with it and the calibration set with the v2 MBRCalibrationSetExperiment.
plan_three_depth returns v2 parts: v1's plan (same checks, printout and estimate; v1 built v1 parts by name), each
part rebuilt as the v2 class with the same settings. The analysis (reconstruction, analyze, the tomography in
fitting/qsim/mbr_propagator.py), display and save are v1's; endpoint_calibration is re-exported.

Deviations from v1: none of its own; the parts' and jobs' are in mbr_orthogonality.py and mbr_ortho_column.py. The
workload printout's time estimate is v1's (3.76 s per point at 1200 reps, measured on v1).
"""
from __future__ import annotations

from experiments.qsim import mbr_ham_tomo as _v1
from experiments.qsim.mbr_ham_tomo import endpoint_calibration  # noqa: F401  (v1's, pure)
from mmlab.experiments.qsim.mbr_calibration_set import calibration_kwargs
from mmlab.experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment


class MBRHamTomoExperiment(_v1.MBRHamTomoExperiment):
    """v1's tomography over Orthogonality parts; the parts are v2 MBROrthogonalityExperiments."""

    child_class = MBROrthogonalityExperiment

    @classmethod
    def plan_three_depth(cls, calibration, campaign, N=1, step=10, reps=1000, batch_size=5):
        """v1's q = [0, s, 2s] pilot plan (submits nothing, prints the workload), with v2 parts."""
        parts = _v1.MBRHamTomoExperiment.plan_three_depth.__func__(
            cls, calibration, campaign, N=N, step=step, reps=reps, batch_size=batch_size)
        return [cls.child_class(p.occupations, p.swap_stors, cycle=p.cycle, calibration=p.calibration,
                                cycle_branches=p.cycle_branches, detunings=p.detunings, sync_cycles=p.sync_cycles,
                                reps=p.reps, notes=p.notes)
                for p in parts]

    @classmethod
    def _from_manifest_kwargs(cls, manifest, path):
        return calibration_kwargs(manifest)
