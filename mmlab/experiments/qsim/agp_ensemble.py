"""Disorder-ensemble AGP assembly with v2 population jobs. v1: experiments/qsim/agp_ensemble.py.

The v1 classes do not run programs: their acquire hands job overrides to a CharacterizationRunner, then analyzes and
saves. They work with v2 jobs except for one check: AssembledExperiment.acquire refuses a runner whose ExptClass is
not exactly `child_class` (v1's FockPopulationEnsembleExperiment), and the scan builds its parts from its own
`child_class`. So this module only re-points `child_class`:
  CentralBosonAGPEnsembleExperiment       child_class = v2 FockPopulationEnsembleExperiment
  CentralBosonAGPEnsembleDisorderScan     child_class = the class above
Everything else (job overrides, analysis, theory, save, from_manifest, from_h5file, display) is v1's, unchanged, and
the v1 pure functions it calls (fitting/qsim/agp_ensemble.py, theory/qsim/agp_ensemble.py) are used as they are.
Class names are v1's, so saved manifests name the same classes and load with either module.

Deviations from v1: none of its own. The jobs' deviations are in fock_population_ensemble.py: their time axis uses
the v2 recorded floquet_cycle_us (1-3% longer than v1's cycle) and disorder_frequency_words are v2 frequency words.
"""
from __future__ import annotations

from experiments.qsim import agp_ensemble as _v1
from mmlab.experiments.qsim.fock_population_ensemble import FockPopulationEnsembleExperiment


class CentralBosonAGPEnsembleExperiment(_v1.CentralBosonAGPEnsembleExperiment):
    """v1's one-direction, one-W ensemble AGP; its jobs are v2 FockPopulationEnsembleExperiments."""

    child_class = FockPopulationEnsembleExperiment


class CentralBosonAGPEnsembleDisorderScan(_v1.CentralBosonAGPEnsembleDisorderScan):
    """v1's W sweep over shared patterns; its parts are the v2 CentralBosonAGPEnsembleExperiment."""

    child_class = CentralBosonAGPEnsembleExperiment
