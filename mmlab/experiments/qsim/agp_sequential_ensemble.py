"""Heralded sequential disorder-ensemble AGP and metric assembly with v2 population jobs. v1:
experiments/qsim/agp_sequential_ensemble.py.

As agp_ensemble.py: the v1 classes run no programs (acquire hands job overrides to the runner, then analyzes and
saves each W), and only `child_class` ties them to v1 jobs (AssembledExperiment.acquire requires runner.ExptClass to
be exactly child_class; the scan builds its parts from its child_class). So:
  CentralBosonAGPSequentialEnsembleExperiment     child_class = v2 FockPopulationSequentialEnsembleExperiment
  CentralBosonAGPSequentialEnsembleDisorderScan   child_class = the class above
Everything else is v1's, unchanged: the module's pure functions (resolve_disorder_patterns,
validate_sequential_ensemble_readouts, validate_sequential_ensemble_children, sequential_calibration_counts, imported
here), job overrides, the metric analysis (fitting/qsim/agp_metric.py), theory, stages, save, from_manifest,
from_h5file and displays. Class names are v1's, so saved manifests load with either module.

The notebook flow (measurement_notebooks/jonginn/agp_sequential_ensemble_measurement.py) with v2 classes:
calibration = mmlab...multiparity_confusion_matrix_sequential.HeraldedMultiParityConfusionMatrixSequentialExperiment,
walk = mmlab...fock_population_sequential_ensemble.FockPopulationSequentialHeraldExperiment, ensemble runner =
mmlab...fock_population_sequential_ensemble.FockPopulationSequentialEnsembleExperiment, scan = this module's.

Deviations from v1: none of its own; the jobs' are in fock_population_sequential_ensemble.py (time axis from the v2
recorded floquet_cycle_us, v2 frequency words).
"""
from __future__ import annotations

from experiments.qsim import agp_sequential_ensemble as _v1
from experiments.qsim.agp_sequential_ensemble import (  # noqa: F401  (v1's pure functions)
    resolve_disorder_patterns,
    sequential_calibration_counts,
    validate_sequential_ensemble_children,
    validate_sequential_ensemble_readouts,
)
from mmlab.experiments.qsim.fock_population_sequential_ensemble import FockPopulationSequentialEnsembleExperiment


class CentralBosonAGPSequentialEnsembleExperiment(_v1.CentralBosonAGPSequentialEnsembleExperiment):
    """v1's one-W occupation union and metric; its jobs are v2 FockPopulationSequentialEnsembleExperiments."""

    child_class = FockPopulationSequentialEnsembleExperiment


class CentralBosonAGPSequentialEnsembleDisorderScan(_v1.CentralBosonAGPSequentialEnsembleDisorderScan):
    """v1's W scan; its parts are the v2 CentralBosonAGPSequentialEnsembleExperiment."""

    child_class = CentralBosonAGPSequentialEnsembleExperiment
