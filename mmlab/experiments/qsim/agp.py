"""Central-boson AGP assembly with v2 population jobs. v1: experiments/qsim/agp.py.

The v1 classes run no programs: CentralBosonAGPExperiment (one W) hands job overrides to a runner whose ExptClass must
be exactly its child_class (AssembledExperiment.acquire), and CentralBosonAGPDisorderScan (W by W) analyzes and saves
each W, then the scan. They are v1's here with:
  CentralBosonAGPExperiment      child_class = v2 FockPopulationExperiment (mmlab/experiments/qsim/fock_population.py)
  CentralBosonAGPDisorderScan    child_class = the class above, and three methods in which v1 named its v1 classes
                                 directly (copied with the names replaced, nothing else changed):
                                 from_pattern (built v1 parts), acquire (required runner.ExptClass to be v1's
                                 FockPopulationExperiment), from_job_files (loaded the files with v1's classes).
Everything else (analysis, theory, stages, save, from_manifest, from_h5file, from_saved_parts, displays) is v1's,
unchanged; the module's pure helpers are re-exported. Class names are v1's, so saved manifests load with either module.

What stays v1 (works unchanged on saved data, whichever image measured it): load_scan, load_scans, list_scans,
registered_scans, agp_table, display_scans (they read saved data sets with the v1 classes).

Deviations from v1: none of their own. The jobs' are in fock_population.py and floquet_train.py: the time axis comes
from the recorded v2 floquet_cycle_us (1-3% longer than v1's cycle for the same dataset and sync), and the recorded
couplings 1 / (4 pi_frac T) change by the same factor.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from experiments.assembled_data import ASSEMBLED_DIR, experiment_root
from experiments.data_paths import JOB_ID_RE
from experiments.qsim import agp as _v1
from experiments.qsim.agp import (  # noqa: F401  (v1's pure helpers)
    NUMBERS,
    calibration_shots,
    direction_sector,
    part_name,
    rms_khz,
    sector_dimension,
)
from mmlab.experiments.qsim.fock_population import FockPopulationExperiment


class CentralBosonAGPExperiment(_v1.CentralBosonAGPExperiment):
    """v1's one-W population set and correlations; its jobs are v2 FockPopulationExperiments."""

    child_class = FockPopulationExperiment


class CentralBosonAGPDisorderScan(_v1.CentralBosonAGPDisorderScan):
    """v1's W scan; its parts are the v2 CentralBosonAGPExperiment."""

    child_class = CentralBosonAGPExperiment

    @classmethod
    def from_pattern(cls, disorder_khz, pattern, photon_sector_number, direction, swap_stors,
                     cycles, ro_stor=None, calibration=None, notes=""):
        """v1: plan a scan, detunings(W) = 1e-3 * W * pattern (MHz), pattern scaled to unit RMS."""
        pattern = np.asarray(pattern, dtype=float)
        rms = np.sqrt(np.mean(pattern**2)) if pattern.size else 0.
        if rms > 0:
            pattern = pattern / rms
        elif any(strength != 0 for strength in disorder_khz):
            raise ValueError("nonzero disorder needs a nonzero pattern")
        parts = [cls.child_class(photon_sector_number, direction, swap_stors, cycles,
                                 (1e-3 * strength * pattern).tolist(), ro_stor=ro_stor,
                                 disorder_khz=strength, calibration=calibration, notes=notes)
                 for strength in disorder_khz]
        return cls(parts, notes=notes)

    @classmethod
    def from_job_files(cls, paths, direction, complete_only=True, notes=""):
        """v1: assemble population job files of one direction (autocorrelation jobs only), grouped into parts by
        photon number, storages, cycles and detunings; with complete_only an incomplete W is left out, warned."""
        job_class = cls.child_class.child_class
        groups = {}
        for path in paths:
            job = job_class.from_h5file(path, load_shots=False)
            expt = job.cfg.expt
            if int(expt.ro_stor) != int(direction):
                continue
            key = (sum(expt.occupations), tuple(expt.swap_stors), tuple(expt.floquet_cycles),
                   tuple(np.round(np.asarray(expt.detunings, dtype=float), 12)))
            match = JOB_ID_RE.search(Path(path).name)
            groups.setdefault(key, []).append((job, match.group(0) if match else Path(path).stem))
        parts = []
        for key, members in groups.items():
            jobs, job_ids = zip(*members)
            try:
                parts.append(cls.child_class.from_children(
                    jobs, job_ids=job_ids, direction=direction,
                    disorder_khz=round(rms_khz(key[-1]), 6)))
            except ValueError as error:
                if not complete_only:
                    raise
                warnings.warn(f"left out W = {rms_khz(key[-1]):g} kHz ({len(jobs)} jobs): {error}",
                              stacklevel=2)
        return cls(parts, notes=notes)

    def acquire(self, runner, name, analyze_kwargs=None, directory=None, batch_size=10,
                **execute_kwargs):
        """v1: acquire W by W (one runner.execute per W), analyze and save each W, then the scan. -> manifest path."""
        job_class = self.child_class.child_class
        if runner.ExptClass is not job_class:
            raise TypeError(f"runner.ExptClass is {runner.ExptClass.__name__}; "
                            f"{type(self).__name__} needs {job_class.__name__} ({job_class.__module__})")
        analyze_kwargs = dict(analyze_kwargs or {})
        if directory is None:
            experiment_path = getattr(getattr(runner, "station", None), "experiment_path", None)
            directory = None if experiment_path is None else Path(experiment_path) / ASSEMBLED_DIR
        if directory is not None:
            self._check_names(name, directory)
        for part in self.children:
            part.children = list(runner.execute(overrides=part.job_overrides(),
                                                batch_size=batch_size, **execute_kwargs))
            part.job_ids = list(runner.last_job_ids)
            if directory is None:
                directory = experiment_root(part.children[0].fname) / ASSEMBLED_DIR
                self._check_names(name, directory)
            part.analyze(**analyze_kwargs)
            part.save(part_name(name, part.disorder_khz), directory=directory)
        self.analyze(**analyze_kwargs)
        return self.save(name, directory=directory)
