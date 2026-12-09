# -*- coding: utf-8 -*-
"""A set of Stark-shift calibration jobs over occupations, and its phase correction.

An assembled class (docs/qsim/mbr_redesign.md, sections 1, 2 and 5): it holds
one :class:`MBRStarkCalExperiment` per occupation and never goes to the
worker itself. It gives the measured phase per entire Floquet cycle of every
occupation, and turns it into the analyzer phase correction that the time
trace programs subtract.

    cal = MBRCalibrationSetExperiment(occupations, cycle_pairs=range(65),
                                      swap_stors=[1, 2, 3, 4])
    cal.acquire(runner, batch_size=10)     # runner.ExptClass is MBRStarkCalExperiment
    cal.analyze(); cal.display()
    cal.save("stark_n2")                   # MBRCalibrationSetExperiment_stark_n2.yaml + .h5
    cal.phase_for((3, 0, 0, 0, 0))         # deg / cycle, for one occupation

    cal = MBRCalibrationSetExperiment.from_manifest(path)

The runner carries the settings every MBR job shares (reset, readout, reps
defaults); this class adds what to sweep.
"""
import matplotlib.pyplot as plt
import numpy as np
from slab import AttrDict

from experiments.assembled_data import AssembledExperiment
from experiments.qsim.mbr_saved import saved_parameters
from experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment
from fitting.qsim import mbr_phase


class MBRCalibrationSetExperiment(AssembledExperiment):
    """StarkCal jobs over occupations; gives ``phase_for(occupation)``."""

    child_class = MBRStarkCalExperiment

    def __init__(self, occupations, cycle_pairs, swap_stors, sync_cycles=10,
                 reps=1500, notes=""):
        super().__init__(notes=notes)
        self.occupations = [tuple(int(n) for n in o) for o in occupations]
        self.cycle_pairs = [int(n) for n in cycle_pairs]
        self.swap_stors = [int(stor) for stor in swap_stors]
        self.sync_cycles = int(sync_cycles)
        self.reps = int(reps)

    # -- acquisition ------------------------------------------------------

    def job_overrides(self):
        """-> one expt-config override dict per occupation."""
        return [self.child_class.job_config(occupation, self.cycle_pairs,
                                            self.swap_stors, self.sync_cycles,
                                            self.reps)
                for occupation in self.occupations]

    @classmethod
    def from_children(cls, children, job_ids=(), notes=""):
        """Assemble already acquired or loaded StarkCal jobs.

        The occupations, cycle pairs and swap modes are read from the jobs'
        cfg.expt, in job order.
        """
        children = list(children)
        if not children:
            raise ValueError("a calibration set needs at least one StarkCal job")
        first = children[0].cfg.expt
        cycle_pairs = [int(n) for n in first.n_cycle_pairs]
        swap_stors = [int(stor) for stor in first.swap_stors]
        for child in children[1:]:
            ecfg = child.cfg.expt
            if [int(n) for n in ecfg.n_cycle_pairs] != cycle_pairs:
                raise ValueError(f"{child.occupation}: different cycle pairs")
            if [int(stor) for stor in ecfg.swap_stors] != swap_stors:
                raise ValueError(f"{child.occupation}: different swap modes")
        occupations = [child.occupation for child in children]
        if len(set(occupations)) != len(occupations):
            raise ValueError("each occupation must appear once")

        calibration = cls(occupations, cycle_pairs, swap_stors,
                          sync_cycles=int(first.get("scramble_sync_cycles", 10)),
                          reps=int(first.reps), notes=notes)
        calibration.children = children
        calibration.job_ids = list(job_ids)
        calibration._check_children()
        return calibration

    def with_replacements(self, replacement, notes=None):
        """-> a new set: this one, with the occupations of ``replacement`` re-measured.

        ``replacement`` is a set acquired over some of this set's occupations.
        Every other occupation keeps its job, so its phase cannot move. Refuses
        a different mode order or Floquet hardware (cycle time, couplings,
        Kerr), and, through ``from_children``, different cycle pairs or swap
        modes. Save the result to give later jobs a manifest to record.
        """
        unknown = set(replacement.occupations) - set(self.occupations)
        if unknown:
            raise ValueError(f"not in this calibration set: {sorted(unknown)}")
        mine = saved_parameters(self.children)
        theirs = saved_parameters(replacement.children)
        if mine.mode_labels != theirs.mode_labels:
            raise ValueError("replacement calibration uses a different mode order")
        if (not np.isclose(mine.hardware.floquet_cycle_us, theirs.hardware.floquet_cycle_us)
                or not np.allclose(mine.hardware.couplings_MHz, theirs.hardware.couplings_MHz)
                or not np.isclose(mine.hardware.physical_kerr_MHz,
                                  theirs.hardware.physical_kerr_MHz)):
            raise ValueError("Floquet hardware changed; do not mix partial calibration jobs")

        new_children = dict(zip(replacement.occupations, replacement.children))
        children = [new_children.get(occupation, child)
                    for occupation, child in zip(self.occupations, self.children)]
        job_ids = []
        if (len(self.job_ids) == len(self.children)
                and len(replacement.job_ids) == len(replacement.children)):
            new_ids = dict(zip(replacement.occupations, replacement.job_ids))
            job_ids = [new_ids.get(occupation, job_id)
                       for occupation, job_id in zip(self.occupations, self.job_ids)]
        return type(self).from_children(children, job_ids=job_ids,
                                        notes=self.notes if notes is None else notes)

    # -- analysis ---------------------------------------------------------

    def analyze(self):
        """Phase per entire Floquet cycle of every occupation, mod 180.

        Runs each job's own ``analyze`` if it has not run yet. Also records
        the jobs' hardware parameters (Floquet cycle time, couplings, Kerr),
        which the phase correction needs.
        """
        self._check_children()
        for child in self.children:
            if "complex_return" not in child.data:
                child.analyze()
            if not np.isfinite(float(child.data["phase_per_cycle"])):
                raise ValueError(f"{child.occupation} has no phase fit; "
                                 f"see its display()")
        saved = saved_parameters(self.children)
        self.data = AttrDict(dict(
            occupations=list(self.occupations),
            physical_cycles=np.asarray(self.children[0].data["physical_cycles"]),
            complex_returns=np.asarray([c.data["complex_return"] for c in self.children]),
            phase_mod180=np.asarray([float(c.data["phase_per_cycle"]) for c in self.children]),
            phase_error=np.asarray([float(c.data["phase_error"]) for c in self.children]),
            hardware=saved.hardware,
            mode_labels=saved.mode_labels,
        ))
        return self.data

    def phase_correction(self, cycle_branches=0, correction_sign=1.):
        """-> the analyzer correction per occupation, in deg / physical cycle.

        ``cycle_branches`` picks the 180 deg/cycle branch: one integer for
        every occupation, a list in occupation order, or a dict
        ``{occupation: branch}`` (unlisted occupations get 0). The M1
        self-Kerr phase is removed; see
        :func:`fitting.qsim.mbr_phase.build_phase_correction`.
        ``calibration_manifest`` records where it came from, if saved.
        """
        if "phase_mod180" not in self.data:
            self.analyze()
        branches = mbr_phase.cycle_branches(self.occupations, cycle_branches)
        correction = mbr_phase.build_phase_correction(
            self.occupations, self.data.phase_mod180, branches,
            self.data.hardware.physical_kerr_MHz,
            self.data.hardware.floquet_cycle_us,
            correction_sign=correction_sign)
        correction.calibration_manifest = (
            str(self.manifest_path) if self.manifest_path else None)
        return correction

    def phase_for(self, occupation, cycle_branch=0):
        """-> the analyzer correction of one occupation, in deg / physical cycle."""
        occupation = tuple(int(n) for n in occupation)
        if occupation not in self.occupations:
            raise KeyError(f"{occupation} is not in this calibration set")
        correction = self.phase_correction({occupation: cycle_branch})
        return correction.phase_by_occupation[occupation]

    def display(self, ncols=None):
        """Each job's fit in a grid, then the phase-per-cycle summary."""
        if "phase_mod180" not in self.data:
            self.analyze()
        count = len(self.children)
        if ncols is None:
            nrows = max(1, int(np.floor(np.sqrt(count))))
            ncols = int(np.ceil(count / nrows))
        else:
            ncols = min(int(ncols), count)
            nrows = int(np.ceil(count / ncols))
        fig = plt.figure(figsize=(7 * ncols, 4 * nrows), constrained_layout=True)
        subfigures = fig.subfigures(nrows, ncols, squeeze=False)
        for child, subfigure in zip(self.children, subfigures.flat):
            child.display(fig=subfigure)
        for subfigure in subfigures.flat[count:]:
            subfigure.set_visible(False)

        rows = np.arange(count)
        summary, ax = plt.subplots(figsize=(9, max(4, 0.35 * count + 2)),
                                   constrained_layout=True)
        ax.errorbar(self.data.phase_mod180, rows, xerr=self.data.phase_error, fmt="o")
        ax.axvline(0., color="0.7")
        ax.set(xlabel="measured phase mod 180 (deg / entire cycle)",
               ylabel="occupation", title="entire-cycle calibration summary")
        ax.set_yticks(rows)
        ax.set_yticklabels([str(o) for o in self.occupations])
        ax.invert_yaxis()
        return summary

    # -- persistence ------------------------------------------------------

    def manifest_parameters(self):
        return dict(occupations=[list(o) for o in self.occupations],
                    cycle_pairs=self.cycle_pairs,
                    swap_stors=self.swap_stors)

    # Per job and point (occupation, point[, Ramsey pair]): the readout stage and the phase fit.
    STAGE_KEYS = ("ramsey_phases", "avgi", "Pe", "readout_Ig", "readout_Ie", "reps",
                  "return_phase", "phase_fit", "valid_mask", "relative_return")

    def assembled_arrays(self):
        """The arrays of every stage, readout (C1) to the phase per cycle (C4); spec:
        ``docs/qsim/mbr_dataset_stages.md``."""
        arrays = dict(
            occupations=np.asarray(self.occupations, dtype=int),
            physical_cycles=self.data.physical_cycles,
            complex_returns=self.data.complex_returns,
            phase_mod180=self.data.phase_mod180,
            phase_error=self.data.phase_error,
            couplings_MHz=self.data.hardware.couplings_MHz,
        )
        if self.children:
            cfgs = [child.cfg for child in self.children]
            arrays.update(
                ramsey_phases=np.asarray(self.children[0].data["xpts"], dtype=float),
                avgi=np.asarray([np.asarray(c.data["avgi"]).reshape(np.shape(c.data["Pe"]))
                                 for c in self.children], dtype=float),
                Pe=np.asarray([c.data["Pe"] for c in self.children], dtype=float),
                readout_Ig=np.asarray([cfg.device.readout.Ig[cfg.expt.qubits[0]] for cfg in cfgs], dtype=float),
                readout_Ie=np.asarray([cfg.device.readout.Ie[cfg.expt.qubits[0]] for cfg in cfgs], dtype=float),
                reps=np.asarray([int(cfg.expt.reps) for cfg in cfgs]),
                **{key: np.asarray([c.data[key] for c in self.children])
                   for key in ("return_phase", "phase_fit", "valid_mask", "relative_return")})
        return arrays

    def assembled_attrs(self):
        hardware = self.data.hardware
        return dict(
            floquet_cycle_us=float(hardware.floquet_cycle_us),
            physical_kerr_MHz=float(hardware.physical_kerr_MHz),
            hardware_source=str(hardware.source),
            mode_labels=list(self.data.mode_labels),
        )

    @classmethod
    def from_h5file(cls, path):
        """-> the calibration set from its top-level HDF5 alone, with ``data`` as ``analyze()``
        leaves it, and the per-point stage arrays in ``data.stages``.

        The phase fit of each occupation is done again from the saved complex returns
        (``mbr_phase.fit_closed_cycle_phase``) and must give the saved phase and error. So
        ``phase_correction()``, ``display()`` of the summary and :meth:`stage_figures` work
        without the job files.
        """
        self = super().from_h5file(path)
        saved, attrs = self.data, self.attrs
        self.saved = saved
        self.occupations = [tuple(int(n) for n in o) for o in saved["occupations"]]
        cycles = np.asarray(saved["physical_cycles"])
        fits = [mbr_phase.fit_closed_cycle_phase(row, cycles) for row in saved["complex_returns"]]
        for name, key in (("phase_per_cycle", "phase_mod180"), ("phase_error", "phase_error")):
            refit = np.asarray([float(fit[name]) for fit in fits])
            if not np.allclose(refit, saved[key], rtol=1e-9, atol=1e-12, equal_nan=True):
                raise ValueError(f"{path}: the phase fit gives another {key} than the saved one")
        hardware = AttrDict(dict(floquet_cycle_us=float(attrs["floquet_cycle_us"]),
                                 couplings_MHz=np.asarray(saved["couplings_MHz"], dtype=float),
                                 physical_kerr_MHz=float(attrs["physical_kerr_MHz"]),
                                 source=attrs.get("hardware_source", "")))
        stages = AttrDict({key: saved[key] for key in cls.STAGE_KEYS if key in saved})
        stages.update({key: np.asarray([fit[key] for fit in fits])
                       for key in ("return_phase", "phase_fit", "valid_mask", "relative_return")})
        self.data = AttrDict(dict(
            occupations=list(self.occupations), physical_cycles=cycles,
            complex_returns=np.asarray(saved["complex_returns"]),
            phase_mod180=np.asarray(saved["phase_mod180"]), phase_error=np.asarray(saved["phase_error"]),
            hardware=hardware, mode_labels=list(attrs["mode_labels"]), stages=stages))
        return self

    @staticmethod
    def rebuild_settings(saved):
        """-> {}: ``analyze()`` has no settings (``tools/rebuild_assembled.py``)."""
        return {}

    def stage_figures(self):
        """-> [(name, caption, figure)] of the stages in ``data`` (vault notes)."""
        from experiments.qsim.mbr_stage_figures import calibration_stage_figures
        return calibration_stage_figures(self)

    def stage_provenance(self):
        """-> one Markdown line on the settings of the stages, for the vault note."""
        hardware = self.data.hardware
        return (f"{len(self.occupations)} occupations, Floquet cycle {hardware.floquet_cycle_us:.4f} us, "
                f"M1 Kerr {1e3 * hardware.physical_kerr_MHz:.2f} kHz; points below 0.1 of the median "
                f"return are left out of the phase fit.")
