"""Single-shot recalibration for long qsim campaigns, with the v2 Histogram. v1: experiments/qsim/readout_calibration.py.

v1's singleshot_runner builds a CharacterizationRunner of v1 HistogramExperiments; here the same runner (same
defaults, same postprocessor) runs the v2 HistogramExperiment (mmlab/experiments/single_qubit/single_shot.py).
singleshot_postproc (analyze, then write the fitted readout settings into station.hardware_cfg) and
recalibrate_before_batch (the before_batch callback of MBRSpectrumExperiment.acquire) are v1's, unchanged.

Limits: CharacterizationRunner needs a MultimodeStation-like station (hardware_config_file, data_path, im, ...),
as on v1; labdev runs v2 jobs through mmlab/jobs.py instead, and has no runner of its own for this.
Deviations from v1: none.
"""
from __future__ import annotations

from experiments.characterization_runner import CharacterizationRunner
from experiments.qsim.readout_calibration import recalibrate_before_batch, singleshot_postproc  # noqa: F401  (v1's)
from mmlab.experiments.single_qubit.single_shot import HistogramExperiment
from slab import AttrDict


def singleshot_runner(station, client=None, use_queue=False, reps=5000, avoid_yoko=True):
    """A g/e Histogram runner (v2 HistogramExperiment) with the standard calibration postprocessor (v1)."""
    return CharacterizationRunner(
        station=station, ExptClass=HistogramExperiment,
        default_expt_cfg=AttrDict(dict(
            reps=reps, relax_delay=2000, check_f=False, active_reset=False,
            man_reset=False, storage_reset=False, qubit=0, qubits=[0],
            pulse_manipulate=False, prepulse=False, pre_sweep_pulse=None,
            gate_based=True, avoid_yoko=avoid_yoko)),
        postprocessor=singleshot_postproc, job_client=client, use_queue=use_queue)
