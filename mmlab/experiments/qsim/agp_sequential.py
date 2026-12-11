"""Sequential AGP assembly with v2 sequential population jobs. v1: experiments/qsim/agp_sequential.py.

As agp.py: the v1 classes run no programs; only child_class ties them to v1 jobs. So:
  CentralBosonAGPSequentialExperiment     child_class = v2 FockPopulationSequentialReadoutExperiment
                                          (mmlab/experiments/qsim/fock_population_sequential.py)
  CentralBosonAGPSequentialDisorderScan   child_class = the class above
Everything else (job overrides, the per-direction analysis, from_pattern, acquire, save, from_manifest) is v1's,
unchanged: v1's sequential classes already build their parts and jobs from cls.child_class.

Deviations from v1: none of their own; the jobs' are in fock_population_sequential.py (v2 recorded Floquet cycle).
Kept from v1: the scan's from_job_files is the plain scan's (v1 inherited it), which assembles non-sequential parts,
so it fails for a sequential scan, as on v1.
"""
from __future__ import annotations

from experiments.qsim import agp_sequential as _v1
from mmlab.experiments.qsim.fock_population_sequential import FockPopulationSequentialReadoutExperiment


class CentralBosonAGPSequentialExperiment(_v1.CentralBosonAGPSequentialExperiment):
    """v1's one-W occupation union and all requested directions; its jobs are v2 sequential population jobs."""

    child_class = FockPopulationSequentialReadoutExperiment


class CentralBosonAGPSequentialDisorderScan(_v1.CentralBosonAGPSequentialDisorderScan):
    """v1's sequential W scan; its parts are the v2 CentralBosonAGPSequentialExperiment."""

    child_class = CentralBosonAGPSequentialExperiment
