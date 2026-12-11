"""MBR spectrum with v2 jobs. v1: experiments/qsim/mbr_spectrum.py.

v1's MBRSpectrumExperiment runs no program: acquire (also with before_batch, the readout recalibration between
batches) hands job_overrides() to a runner whose ExptClass must be exactly `child_class`. Here child_class is the v2
MBRTimeTraceExperiment (mmlab/experiments/qsim/mbr_time_trace.py), and from_manifest loads the calibration set it
names with the v2 MBRCalibrationSetExperiment. Everything else (planning, assembly, the whole analysis chain, display,
save, self_kerr_scan and the module's analysis functions) is v1's, unchanged; self_kerr_scan is re-exported.

Deviations from v1: none of its own; the jobs' are in mbr_time_trace.py. The time axis is the jobs' recorded v2
Floquet cycle (derived_params), 1-3% longer than v1's for the same dataset and sync.
"""
from __future__ import annotations

from experiments.qsim import mbr_spectrum as _v1
from experiments.qsim.mbr_spectrum import self_kerr_scan  # noqa: F401  (v1's, pure)
from mmlab.experiments.qsim.mbr_calibration_set import calibration_kwargs
from mmlab.experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment


class MBRSpectrumExperiment(_v1.MBRSpectrumExperiment):
    """v1's spectrum of diagonal TimeTrace jobs; its jobs are v2 MBRTimeTraceExperiments."""

    child_class = MBRTimeTraceExperiment

    @classmethod
    def _from_manifest_kwargs(cls, manifest, path):
        return calibration_kwargs(manifest)
