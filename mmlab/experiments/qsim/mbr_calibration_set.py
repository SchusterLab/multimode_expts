"""MBR Stark calibration set with v2 jobs. v1: experiments/qsim/mbr_calibration_set.py.

v1's MBRCalibrationSetExperiment runs no program: its acquire hands job_overrides() to a runner whose ExptClass must
be exactly `child_class` (AssembledExperiment.acquire), and from_manifest loads the jobs with child_class.from_h5file.
Here child_class is the v2 MBRStarkCalExperiment (mmlab/experiments/qsim/mbr_stark_cal.py); job planning, assembly,
analysis (phase_correction), save and display are v1's, unchanged. The class name is v1's, so a saved manifest loads
with either module.

Deviations from v1: none of its own. The jobs' are in mbr_stark_cal.py and floquet_train.py: the Floquet cycle of a
v2 job is 1-3% longer than v1's, so the per-cycle phase it calibrates must be measured on v2, not taken from v1.
"""
from __future__ import annotations

from experiments.qsim import mbr_calibration_set as _v1
from mmlab.experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment


class MBRCalibrationSetExperiment(_v1.MBRCalibrationSetExperiment):
    """v1's set of StarkCal jobs; its jobs are v2 MBRStarkCalExperiments."""

    child_class = MBRStarkCalExperiment


def calibration_kwargs(manifest) -> dict:
    """-> {'calibration': the v2 calibration set its manifest names} or {} (v1's _from_manifest_kwargs loaded it with
    the v1 class)."""
    calibration = manifest.get("calibration_manifest")
    return dict(calibration=MBRCalibrationSetExperiment.from_manifest(calibration)) if calibration else {}
