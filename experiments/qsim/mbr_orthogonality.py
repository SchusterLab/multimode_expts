# -*- coding: utf-8 -*-
"""The matrix M_q[decoder, initial] from ortho columns: MBROrthogonalityExperiment.

An assembled class (docs/qsim/mbr_redesign.md, sections 1, 2 and 5): one
:class:`MBROrthoColumnExperiment` per initial occupation, all at the same
number of Floquet cycles ``q``. It never goes to the worker itself. At
``q = 0`` (the default) the matrix is the encoder/decoder overlap: its
off-diagonal part is the leakage between access paths.

    ortho = MBROrthogonalityExperiment(occupations, swap_stors=[2, 3, 4, 5])
    ortho.acquire(runner, batch_size=10)   # runner.ExptClass is MBROrthoColumnExperiment
    ortho.analyze(); ortho.display()
    ortho.save("ortho_n2")                 # MBROrthogonalityExperiment_ortho_n2.yaml + .h5

    ortho = MBROrthogonalityExperiment.from_manifest(path)

At ``q > 0`` a ``calibration`` (a saved :class:`MBRCalibrationSetExperiment`)
supplies each decoder's Stark-shift correction, played on the pulse.
``MBRHamTomoExperiment`` combines these matrices at q = 0, q, 2q, ...

The matrix arithmetic and the display are carried over from the old
``MBROrthogonalityExperiment`` (now in ``deprecated/legacy_mbr.py``) without
changes.
"""
import matplotlib.pyplot as plt
import numpy as np
from slab import AttrDict

from experiments.assembled_data import AssembledExperiment
from experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment
from experiments.qsim.mbr_saved import saved_parameters


def matrix_stages(raw_matrix, correction, cycle):
    """-> the matrix and its normalized forms, from the raw matrix ``M[j, i]`` (decoder j,
    encoder i) and the analysis phase per cycle of each element (deg; 0 for new jobs)."""
    matrix = raw_matrix * np.exp(-1j * np.deg2rad(cycle * correction))
    amplitude = np.abs(matrix)
    power = amplitude ** 2
    diagonal_amplitude = np.abs(np.diag(matrix))
    denominator = np.outer(diagonal_amplitude, diagonal_amplitude)
    normalized_power = power / denominator
    offdiagonal_normalized_power = normalized_power.copy()
    np.fill_diagonal(offdiagonal_normalized_power, 0.)
    return dict(
        raw_matrix=raw_matrix,
        matrix=matrix,
        analysis_phase_per_cycle_deg=correction,
        amplitude=amplitude,
        power=power,
        diagonal_amplitude=diagonal_amplitude,
        normalized_amplitude=matrix / np.sqrt(denominator),
        normalized_power=normalized_power,
        offdiagonal_normalized_power=offdiagonal_normalized_power,
        column_leakage=np.sum(offdiagonal_normalized_power, axis=0),
    )


class MBROrthogonalityExperiment(AssembledExperiment):
    """Ortho columns over the initial occupations, all at one ``q``."""

    child_class = MBROrthoColumnExperiment

    def __init__(self, occupations, swap_stors, cycle=0, calibration=None,
                 cycle_branches=0, detunings=None, sync_cycles=10, reps=300,
                 notes=""):
        """``occupations`` are both the initial and the decoded states, so
        the matrix is square. ``cycle_branches`` picks the 180 deg/cycle
        branch of the calibration's correction."""
        super().__init__(notes=notes)
        self.occupations = [tuple(int(n) for n in o) for o in occupations]
        self.swap_stors = [int(stor) for stor in swap_stors]
        self.cycle = int(cycle)
        self.calibration = calibration
        self.cycle_branches = cycle_branches
        self.detunings = (None if detunings is None
                          else [float(d) for d in detunings])
        self.sync_cycles = int(sync_cycles)
        self.reps = int(reps)

    # -- acquisition ------------------------------------------------------

    def job_overrides(self):
        """-> one OrthoColumn override dict per initial occupation.

        Each decoder's analyzer correction comes from
        ``calibration.phase_correction(cycle_branches)``, which needs the
        calibration set saved, so every job can record where it came from.
        """
        if self.calibration is None:
            phases = {occupation: 0. for occupation in self.occupations}
            manifest = None
        else:
            if self.calibration.manifest_path is None:
                raise ValueError("save() the calibration set first, so the jobs "
                                 "can record its manifest path")
            phases = self.calibration.phase_correction(self.cycle_branches).phase_by_occupation
            manifest = self.calibration.manifest_path
        decoder_phases = [phases[occupation] for occupation in self.occupations]
        return [self.child_class.job_config(
                    initial, self.occupations, self.swap_stors, cycle=self.cycle,
                    decoder_phases_deg=decoder_phases, calibration_manifest=manifest,
                    detunings=self.detunings, sync_cycles=self.sync_cycles,
                    reps=self.reps)
                for initial in self.occupations]

    @classmethod
    def from_children(cls, children, job_ids=(), notes="", calibration=None):
        """Assemble already acquired or loaded OrthoColumn jobs.

        The occupations are the jobs' decoder list, which must also be the
        set of their initial occupations. The jobs (and ``job_ids``, if one
        per job) are put in that order, so job ``i`` is column ``i``.
        ``calibration`` is the set the jobs were acquired with, if any.
        """
        children = list(children)
        if not children:
            raise ValueError("an orthogonality matrix needs at least one OrthoColumn job")
        first = children[0]
        occupations = first.decoder_occupations
        swap_stors = [int(stor) for stor in first.cfg.expt.swap_stors]
        for child in children:
            if child.decoder_occupations != occupations:
                raise ValueError(f"{child.initial_occupation}: different decoders")
            if child.cycle != first.cycle:
                raise ValueError(f"{child.initial_occupation}: q = {child.cycle}, "
                                 f"not {first.cycle}")
            if [int(stor) for stor in child.cfg.expt.swap_stors] != swap_stors:
                raise ValueError(f"{child.initial_occupation}: different swap modes")
        initials = [child.initial_occupation for child in children]
        if len(set(initials)) != len(initials):
            raise ValueError("each initial occupation must appear once")
        if set(initials) != set(occupations):
            raise ValueError("the initial occupations must be the decoded occupations")

        order = [initials.index(occupation) for occupation in occupations]
        job_ids = list(job_ids)
        if len(job_ids) == len(children):
            job_ids = [job_ids[i] for i in order]
        ecfg = first.cfg.expt
        ortho = cls(occupations, swap_stors, cycle=first.cycle, calibration=calibration,
                    detunings=ecfg.get("detunings", None),
                    sync_cycles=int(ecfg.get("scramble_sync_cycles", 10)),
                    reps=int(ecfg.reps), notes=notes)
        ortho.children = [children[i] for i in order]
        ortho.job_ids = job_ids
        ortho._check_children()
        return ortho

    @classmethod
    def _from_manifest_kwargs(cls, manifest, path):
        from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment

        calibration = manifest.get("calibration_manifest")
        if not calibration:
            return {}
        return dict(calibration=MBRCalibrationSetExperiment.from_manifest(calibration))

    # -- analysis ---------------------------------------------------------

    def analyze(self):
        """The matrix ``M[j, i]``: rows are decoders, columns initial occupations.

        ``raw_matrix`` is the jobs' returns as acquired. ``matrix`` also
        applies any correction a converted job left to analysis
        (``analysis_phase_per_cycle_deg``); for new jobs the two are equal.
        The raw matrix is deliberately not divided by its diagonal: those
        values are the diagnostic.
        """
        self._check_children()
        for child in self.children:
            if "complex_return" not in child.data:
                child.analyze()
        raw_matrix = np.column_stack([child.data["complex_return"]
                                      for child in self.children]).astype(complex)
        correction = np.column_stack([child.analysis_phase_per_cycle_deg
                                      for child in self.children])
        saved = saved_parameters(self.children)
        self.data = AttrDict(dict(
            occupations=list(self.occupations),
            mode_labels=saved.mode_labels,
            cycle=self.cycle,
            **matrix_stages(raw_matrix, correction, self.cycle),
            matrix_orientation="rows=decoder, columns=encoder",
            hardware=saved.hardware,
        ))
        return self.data

    def display(self, figsize=None):
        """Raw |M|, raw off-diagonal |M|, and normalized off-diagonal power.

        ``figsize`` defaults to a width that grows with the matrix, so a
        larger basis stays legible.
        """
        if "matrix" not in self.data:
            self.analyze()
        data = self.data
        matrix = np.asarray(data.matrix, dtype=complex)
        labels = [str(tuple(occupation)) for occupation in data.occupations]
        size = len(labels)

        raw_offdiagonal = np.abs(matrix).copy()
        np.fill_diagonal(raw_offdiagonal, 0.)
        panels = [
            (np.abs(matrix), r"raw $|M_{j i}|$ (diagonal contrast retained)"),
            (raw_offdiagonal, r"raw off-diagonal $|M_{j i}|$"),
            (
                np.asarray(data.offdiagonal_normalized_power, dtype=float),
                r"normalized off-diagonal $|M_{j i}|^2/(|M_{ii}||M_{jj}|)$",
            ),
        ]

        if figsize is None:
            figsize = (max(16, 1.35 * size + 10), 6)
        fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
        for axis, (values, title) in zip(axes, panels):
            image = axis.imshow(values, origin="upper", aspect="equal", cmap="magma", vmin=0.)
            axis.set_title(title)
            axis.set_xlabel("encoder occupation i")
            axis.set_ylabel("decoder occupation j")
            axis.set_xticks(np.arange(size))
            axis.set_yticks(np.arange(size))
            axis.set_xticklabels(labels, rotation=55, ha="right")
            axis.set_yticklabels(labels)
            fig.colorbar(image, ax=axis)
            if size <= 6:
                for row in range(size):
                    for column in range(size):
                        value = values[row, column]
                        text = "nan" if not np.isfinite(value) else f"{value:.3f}"
                        axis.text(column, row, text,
                                  ha="center", va="center", color="cyan", fontsize=8)

        finite_offdiagonal = np.asarray(data.offdiagonal_normalized_power, dtype=float).copy()
        np.fill_diagonal(finite_offdiagonal, np.nan)
        max_leakage = (float(np.nanmax(finite_offdiagonal))
                       if np.any(np.isfinite(finite_offdiagonal)) else np.nan)
        fig.suptitle(
            f"q = {self.cycle} encoder/decoder cross return; "
            f"min diagonal |M|={np.min(data.diagonal_amplitude):.3f}; "
            f"max normalized off-diagonal power={max_leakage:.3g}"
        )
        return fig

    # -- persistence ------------------------------------------------------

    def calibration_manifest(self):
        if self.calibration is None:
            return None
        return self.calibration.manifest_path

    def manifest_parameters(self):
        return dict(occupations=[list(o) for o in self.occupations],
                    swap_stors=self.swap_stors,
                    cycle=self.cycle)

    # Per encoder (column) job: the readout stage, Pe of shape (encoder, decoder, Ramsey pair).
    READOUT_KEYS = ("ramsey_phases", "avgi", "Pe", "readout_Ig", "readout_Ie", "reps")

    def assembled_arrays(self):
        """The arrays of every stage, readout to the normalized matrix."""
        data = self.data
        arrays = dict(
            occupations=np.asarray(self.occupations, dtype=int),
            raw_matrix=data.raw_matrix,
            matrix=data.matrix,
            analysis_phase_per_cycle_deg=data.analysis_phase_per_cycle_deg,
            normalized_power=data.normalized_power,
            column_leakage=data.column_leakage,
            couplings_MHz=data.hardware.couplings_MHz,
        )
        if self.children:
            arrays.update(readout_arrays(self.children))
        return arrays

    def assembled_attrs(self):
        data = self.data
        return dict(
            cycle=int(self.cycle),
            matrix_orientation=str(data.matrix_orientation),
            floquet_cycle_us=float(data.hardware.floquet_cycle_us),
            hardware_source=str(data.hardware.source),
            mode_labels=list(data.mode_labels),
        )

    @classmethod
    def from_h5file(cls, path):
        """-> the matrix from its top-level HDF5 alone, with ``data`` as ``analyze()`` leaves it
        and the readout stage in ``data.readout``.

        The raw matrix must follow from the saved Pe (``Q0 - i Q90`` of each element), and the
        matrix and its normalized forms from the raw matrix; else ``ValueError``.
        """
        self = super().from_h5file(path)
        saved, attrs = self.data, self.attrs
        self.saved = saved
        self.occupations = [tuple(int(n) for n in o) for o in saved["occupations"]]
        self.cycle = int(attrs["cycle"])
        raw = np.asarray(saved["raw_matrix"], dtype=complex)
        readout = AttrDict({key: saved[key] for key in cls.READOUT_KEYS if key in saved})
        if "Pe" in readout:
            check(path, "raw_matrix", quadrature_matrix(readout.Pe, readout.ramsey_phases), raw)
        stages = matrix_stages(raw, np.asarray(saved["analysis_phase_per_cycle_deg"], dtype=float),
                               self.cycle)
        for key in ("matrix", "normalized_power", "column_leakage"):
            check(path, key, stages[key], saved[key])
        hardware = AttrDict(dict(floquet_cycle_us=float(attrs["floquet_cycle_us"]),
                                 couplings_MHz=np.asarray(saved["couplings_MHz"], dtype=float),
                                 source=attrs.get("hardware_source", "")))
        self.data = AttrDict(dict(
            occupations=list(self.occupations), mode_labels=list(attrs["mode_labels"]),
            cycle=self.cycle, **stages, matrix_orientation=str(attrs["matrix_orientation"]),
            hardware=hardware, readout=readout))
        return self

    @staticmethod
    def rebuild_settings(saved):
        """-> {}: ``analyze()`` has no settings (``tools/rebuild_assembled.py``)."""
        return {}

    def stage_figures(self):
        """-> [(name, caption, figure)] of the stages in ``data`` (vault notes)."""
        from experiments.qsim.mbr_stage_figures import orthogonality_stage_figures
        return orthogonality_stage_figures(self)

    def stage_provenance(self):
        """-> one Markdown line on the settings of the stages, for the vault note."""
        size = len(self.occupations)
        return (f"{size} x {size} matrix at q = {self.cycle} Floquet cycles; one job per "
                f"encoder (column), each decoder a row.")


def readout_arrays(children):
    """-> the readout stage of the column jobs: Pe of shape (encoder, decoder, Ramsey pair)."""
    cfgs = [child.cfg for child in children]
    return dict(
        ramsey_phases=np.asarray(children[0].data["xpts"], dtype=float),
        avgi=np.asarray([np.asarray(c.data["avgi"]).reshape(np.shape(c.data["Pe"]))
                         for c in children], dtype=float),
        Pe=np.asarray([c.data["Pe"] for c in children], dtype=float),
        readout_Ig=np.asarray([cfg.device.readout.Ig[cfg.expt.qubits[0]] for cfg in cfgs], dtype=float),
        readout_Ie=np.asarray([cfg.device.readout.Ie[cfg.expt.qubits[0]] for cfg in cfgs], dtype=float),
        reps=np.asarray([int(cfg.expt.reps) for cfg in cfgs]),
    )


def quadrature_matrix(Pe, ramsey_phases):
    """-> M[j, i] = Q0 - i Q90 from Pe of shape (encoder i, decoder j, Ramsey pair)."""
    column = {tuple(pair): index for index, pair in enumerate(np.asarray(ramsey_phases).tolist())}
    Pe = np.asarray(Pe, dtype=float)
    q0 = Pe[..., column[(0., 0.)]] - Pe[..., column[(180., 0.)]]
    q90 = Pe[..., column[(0., 90.)]] - Pe[..., column[(180., 90.)]]
    return (q0 - 1j * q90).T


def check(path, key, recomputed, saved):
    if not np.allclose(recomputed, saved, rtol=1e-9, atol=1e-12, equal_nan=True):
        raise ValueError(f"{path}: {key} does not follow from the saved arrays")
