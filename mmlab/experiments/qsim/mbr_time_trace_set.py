"""MBR time-trace set with v2 jobs. v1: experiments/qsim/mbr_time_trace_set.py.

As mbr_calibration_set.py: v1's class unchanged (assembly, analyze, display, save) with child_class the v2
MBRTimeTraceExperiment (mmlab/experiments/qsim/mbr_time_trace.py), and from_manifest loading the calibration set it
names with the v2 MBRCalibrationSetExperiment (v1 imported the v1 class there).

Deviations from v1: none of its own; the jobs' are in mbr_time_trace.py (v2 Floquet cycle and encoder timing).
"""
from __future__ import annotations

from experiments.qsim import mbr_time_trace_set as _v1
from mmlab.experiments.qsim.mbr_calibration_set import calibration_kwargs
from mmlab.experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment


class MBRTimeTraceSetExperiment(_v1.MBRTimeTraceSetExperiment):
    """v1's TimeTrace set; its jobs are v2 MBRTimeTraceExperiments."""

    child_class = MBRTimeTraceExperiment

    @classmethod
    def _from_manifest_kwargs(cls, manifest, path):
        return dict(realization_record=manifest["parameters"].get("realization_record"),
                    **calibration_kwargs(manifest))
