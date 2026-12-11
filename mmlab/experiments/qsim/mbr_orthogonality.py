"""MBR orthogonality matrix with v2 jobs. v1: experiments/qsim/mbr_orthogonality.py.

v1's MBROrthogonalityExperiment unchanged (job_overrides, from_children, analyze, display, save, from_h5file) with
child_class the v2 MBROrthoColumnExperiment (mmlab/experiments/qsim/mbr_ortho_column.py), so a runner of v2 jobs is
accepted, and from_manifest loading the calibration set it names with the v2 MBRCalibrationSetExperiment. The module's
pure functions (matrix_stages, readout_arrays, quadrature_matrix, check) are re-exported.

Deviations from v1: none of its own; the jobs' are in mbr_ortho_column.py (v2 Floquet cycle, v2 encoder pads: plan
pads for v2 jobs with mmlab.experiments.qsim.mbr_campaign.encoder_pads_us).
"""
from __future__ import annotations

from experiments.qsim import mbr_orthogonality as _v1
from experiments.qsim.mbr_orthogonality import check, matrix_stages, quadrature_matrix, readout_arrays  # noqa: F401
from mmlab.experiments.qsim.mbr_calibration_set import calibration_kwargs
from mmlab.experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment


class MBROrthogonalityExperiment(_v1.MBROrthogonalityExperiment):
    """v1's ortho columns at one q; its jobs are v2 MBROrthoColumnExperiments."""

    child_class = MBROrthoColumnExperiment

    @classmethod
    def _from_manifest_kwargs(cls, manifest, path):
        return calibration_kwargs(manifest)
