# -*- coding: utf-8 -*-
"""Level statistics over disorder realizations: MBRDisorderEnsembleExperiment.

An assembled class of assembled parts (docs/qsim/mbr_redesign.md, sections 2
and 5; docs/qsim/mbr_step7_plan.md, section 3): one
:class:`MBRSpectrumExperiment` per disorder realization, all diagonal, in one
photon-number sector. A realization is one set of pulse detunings; only the
detunings and the realization record change between parts. Acquisition takes
hours, so there is no ``acquire``; the notebook acquires and saves each part,
then combines them::

    plan = plan_diagonal_disorder(cal, campaign.modes, config)
    parts = []
    for record in plan.realizations:
        spectrum = realization_spectrum(plan, record, cal, campaign, config)
        spectrum.acquire(runner); spectrum.analyze(); spectrum.save(f"diag_n2_r{record['realization']}")
        parts.append(spectrum)
    ensemble = MBRDisorderEnsembleExperiment.from_parts(
        parts, realizations=plan.realizations[:len(parts)], calibration=cal)
    analyze_diagonal_disorder(ensemble, plan, config)
    ensemble.display()
    ensemble.save("diag_n2")               # manifest lists the parts' manifests

    ensemble = MBRDisorderEnsembleExperiment.from_manifest(path)

``analyze`` runs, per part, Matrix Pencil on the spectrum, matches the poles
to the part's theory levels, and takes adjacent-gap ratios of both; then it
pools them over realizations (:mod:`fitting.qsim.mbr_disorder`). When every
part covers the complete basis it also gives Tr U(t) and the spectral form
factor; the Sep 10-14 ensemble covers the complete basis.
"""
from dataclasses import dataclass, field
from math import comb
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from slab import AttrDict

from experiments.assembled_data import AssembledExperiment
from experiments.qsim.mbr_spectrum import MBRSpectrumExperiment
from fitting.qsim import mbr_disorder
from theory.qsim.central_boson import fixed_n_hamiltonian

#: The Matrix Pencil settings of the 7-1 campaign's analysis cell (cell 332).
DEFAULT_MATRIX_PENCIL = dict(
    mpm_match_decay=False,
    mpm_track_frequency_tolerance_bins=1.0,
    mpm_merge_frequency_tolerance_bins=0.10,
    mpm_dedup_frequency_tolerance_bins=0.10,
    mpm_minimum_supporting_rows=1,
)


class MBRDisorderEnsembleExperiment(AssembledExperiment):
    """Spectrum parts over disorder realizations, and their level statistics."""

    child_class = MBRSpectrumExperiment

    def __init__(self, realizations, calibration=None, notes=""):
        """``realizations`` is one record (dict) per part, in part order.

        A record holds ``realization`` (its index) and whatever the plan knew:
        ``seed``, ``strength_kHz``, ``direction``, ``onsite_MHz``,
        ``selected_occupations``, ``selection_floor``, ``self_kerr_kHz``, ...
        It goes to the manifest unchanged.
        """
        super().__init__(notes=notes)
        self.realizations = [dict(record) for record in realizations]
        self.calibration = calibration

    def acquire(self, runner, batch_size=10, **execute_kwargs):
        raise NotImplementedError(
            "MBRDisorderEnsembleExperiment is built with from_parts(): acquire and "
            "save one MBRSpectrumExperiment per realization first")

    @classmethod
    def from_parts(cls, spectra, realizations=None, calibration=None, notes=""):
        """Combine Spectrum objects, one per realization.

        They must be one photon-number sector with the same swap modes and
        cycles. ``realizations`` defaults to ``{"realization": index}``
        records. A record with ``onsite_MHz`` must match its part's detunings
        (onsite = -detuning). ``calibration`` defaults to the parts' shared
        calibration set; parts with different calibration manifests are
        refused.
        """
        parts = list(spectra)
        if not parts:
            raise ValueError("a disorder ensemble needs at least one Spectrum")
        if realizations is None:
            realizations = [dict(realization=index) for index in range(len(parts))]
        realizations = [dict(record) for record in realizations]
        if len(realizations) != len(parts):
            raise ValueError(f"{len(parts)} parts but {len(realizations)} realization records")
        labels = [record.get("realization") for record in realizations]
        if None in labels or len(set(labels)) != len(labels):
            raise ValueError(f"each record needs a unique 'realization'; got {labels}")

        first = parts[0]
        sectors = {sum(occupation) for part in parts for occupation in part.occupations}
        if len(sectors) != 1:
            raise ValueError(f"parts span photon numbers {sorted(sectors)}")
        for record, part in zip(realizations, parts):
            label = record["realization"]
            if part.swap_stors != first.swap_stors:
                raise ValueError(f"r={label}: different swap modes")
            if part.cycles != first.cycles:
                raise ValueError(f"r={label}: different cycles")
            if part.detunings is None:
                raise ValueError(f"r={label}: the part records no detunings")
            if "onsite_MHz" in record and not np.allclose(
                    -np.asarray(part.detunings), np.asarray(record["onsite_MHz"])):
                raise ValueError(f"r={label}: onsite_MHz is not -detunings of its part")

        manifests = {str(part.calibration.manifest_path) for part in parts
                     if part.calibration is not None and part.calibration.manifest_path}
        if len(manifests) > 1:
            raise ValueError(f"parts use different calibration sets: {sorted(manifests)}")
        if calibration is None:
            calibration = next((part.calibration for part in parts
                                if part.calibration is not None), None)

        ensemble = cls(realizations, calibration=calibration, notes=notes)
        ensemble.children = parts
        ensemble.job_ids = [job_id for part in parts for job_id in part.job_ids]
        ensemble._check_children()
        return ensemble

    @classmethod
    def from_children(cls, children, job_ids=(), notes="", calibration=None,
                      realizations=None):
        """``from_parts`` with the job IDs a manifest recorded."""
        ensemble = cls.from_parts(children, realizations=realizations,
                                  calibration=calibration, notes=notes)
        ensemble.job_ids = list(job_ids)
        return ensemble

    def part(self, realization):
        """-> the Spectrum part of one realization index."""
        labels = [record["realization"] for record in self.realizations]
        if realization not in labels:
            raise KeyError(f"r={realization} is not in this ensemble; available: {labels}")
        return self.children[labels.index(realization)]

    # -- analysis ---------------------------------------------------------

    def analyze(self, phase_frame="as_acquired", manual_kerr_MHz=None,
                cycle_branches=0, theory_kerr_MHz=None,
                match_tolerance_bins=1.5, edge_fraction=0.10,
                excluded_occupations=(), on_error="raise", readout_refit=False,
                **matrix_pencil_options):
        """Matrix Pencil levels per realization, matched to theory; pooled gap ratios.

        - ``phase_frame``, ``manual_kerr_MHz``, ``cycle_branches``
          go to each part's ``analyze``; ``mpm_*`` options too, over
          :data:`DEFAULT_MATRIX_PENCIL` (``mpm_requested_max_modes`` defaults
          to the sector dimension).
        - Theory levels are each part's ``spectrum.energies_MHz`` (its own
          detunings, couplings and analysis Kerr). ``theory_kerr_MHz`` rebuilds
          them with another Kerr; ``"recorded"`` uses each realization
          record's ``self_kerr_kHz``.
        - ``excluded_occupations`` are left out of every part's analysis (the
          7-1 preview left out ``(0, 3, 0, 0, 0)``); the parts keep their jobs.
        - A pole matches a level within ``match_tolerance_bins`` FFT bins.
        - ``edge_fraction`` of the levels is cut at each edge before the gap
          ratios.
        - ``on_error="skip"`` records a part whose analysis fails and goes on;
          ``"raise"`` stops.
        """
        if on_error not in ("raise", "skip"):
            raise ValueError("on_error must be 'raise' or 'skip'")
        self._check_children()
        options = dict(DEFAULT_MATRIX_PENCIL, **matrix_pencil_options)
        excluded = {tuple(int(n) for n in o) for o in excluded_occupations}
        records = []
        self._analyzed_parts = []
        for record, part in zip(self.realizations, self.children):
            label = record["realization"]
            if excluded:
                kept = [c for c in part.children if c.initial_occupation not in excluded]
                part = MBRSpectrumExperiment.from_children(
                    kept, calibration=part.calibration, notes=part.notes)
            self._analyzed_parts.append(part)
            kerr = theory_kerr_MHz
            if isinstance(kerr, str):
                if kerr != "recorded":
                    raise ValueError("theory_kerr_MHz must be a number, None or 'recorded'")
                kerr = 1e-3 * float(record["self_kerr_kHz"])
            try:
                records.append(self._analyze_part(
                    label, part, options, phase_frame, manual_kerr_MHz,
                    cycle_branches, kerr, match_tolerance_bins, readout_refit))
            except Exception as error:  # noqa: BLE001 -- recorded, per on_error
                if on_error == "raise":
                    raise
                records.append(AttrDict(realization=label, error=repr(error)))
                print(f"r={label}: analysis failed: {error!r}")

        analyzed = [r for r in records if "error" not in r]
        if not analyzed:
            raise RuntimeError("no disorder realization was analyzed")
        dimensions = {r.dimension for r in analyzed}
        if len(dimensions) != 1:
            raise RuntimeError(f"mixed Hilbert-space dimensions: {sorted(dimensions)}")
        dimension = dimensions.pop()
        trim = mbr_disorder.trim_count(edge_fraction, dimension)

        measured_ratios, theory_ratios, ratio_failures = {}, {}, {}
        for r in analyzed:
            r.theory_ratios = mbr_disorder.adjacent_gap_ratios(r.theory_levels_MHz, trim)
            theory_ratios[r.realization] = r.theory_ratios
            try:
                r.measured_ratios = mbr_disorder.adjacent_gap_ratios(r.poles_MHz, trim)
                measured_ratios[r.realization] = r.measured_ratios
            except ValueError as error:
                r.measured_ratios = None
                ratio_failures[r.realization] = f"{len(r.poles_MHz)} poles: {error}"

        data = AttrDict(dict(
            realizations=records,
            dimension=int(dimension),
            trim_count=int(trim),
            edge_fraction=float(edge_fraction),
            theory=mbr_disorder.pooled_statistics(theory_ratios),
            measured=(mbr_disorder.pooled_statistics(measured_ratios)
                      if measured_ratios else None),
            ratio_failures=ratio_failures,
            analysis_settings=dict(phase_frame=phase_frame, manual_kerr_MHz=manual_kerr_MHz,
                                   readout_refit=readout_refit,
                                   theory_kerr_MHz=theory_kerr_MHz,
                                   match_tolerance_bins=match_tolerance_bins,
                                   excluded_occupations=sorted(excluded),
                                   **{k: v for k, v in options.items()}),
        ))
        parts = self._analyzed_parts
        if (len(analyzed) == len(parts)
                and all(part.data.spectrum.complete_basis for part in parts)):
            data.form_factor = mbr_disorder.trace_and_form_factor(
                [part.data.reconstruction.A_norm for part in parts])
            data.form_factor.time_us = np.asarray(parts[0].data.spectrum.time_us)
        else:
            data.form_factor = None
        self.data = data
        return data

    @staticmethod
    def _analyze_part(label, part, options, phase_frame, manual_kerr_MHz,
                      cycle_branches, theory_kerr_MHz, match_tolerance_bins,
                      readout_refit=False):
        """-> one realization's record: poles, theory levels, the match."""
        photon_number = sum(part.occupations[0])
        mode_count = len(part.occupations[0])
        hamiltonian_dimension = comb(photon_number + mode_count - 1, photon_number)
        part_options = dict(options)
        part_options.setdefault("mpm_requested_max_modes", hamiltonian_dimension)
        data = part.analyze(phase_frame=phase_frame, manual_kerr_MHz=manual_kerr_MHz,
                            cycle_branches=cycle_branches,
                            spectrum_method="matrix_pencil", readout_refit=readout_refit,
                            **part_options)
        # The source wrapped the poles into the principal interval, then
        # commented the modulo out; they are used as fitted.
        poles_MHz = np.sort(np.asarray(data.matrix_pencil.modes.frequencies_MHz,
                                       dtype=float))
        if theory_kerr_MHz is None:
            theory_levels_MHz = np.asarray(data.spectrum.energies_MHz, dtype=float)
        else:
            theory_levels_MHz = fixed_n_hamiltonian(
                photon_number, mode_count, data.detunings,
                data.hardware.couplings_MHz, theory_kerr_MHz).energies_MHz
        theory_levels_MHz = np.sort(theory_levels_MHz)
        nyquist_MHz = 0.5 * float(data.matrix_pencil.sampling.sampling_frequency_MHz)
        if np.any(np.abs(theory_levels_MHz) > nyquist_MHz):
            raise RuntimeError(f"r={label}: theory levels lie outside Nyquist")
        match = mbr_disorder.match_levels(
            poles_MHz, theory_levels_MHz,
            match_tolerance_bins * float(data.spectrum.fft_resolution_MHz))
        print(f"r={label}: poles={len(poles_MHz)}, "
              f"matched={match.matched_count}/{len(theory_levels_MHz)}, "
              f"missing={len(match.missing_theory_MHz)}, "
              f"spurious={len(match.spurious_poles_MHz)}, "
              f"MAE={1e3 * match.mae_MHz:.3f} kHz")
        return AttrDict(dict(
            realization=label,
            dimension=int(len(theory_levels_MHz)),
            poles_MHz=poles_MHz,
            theory_levels_MHz=theory_levels_MHz,
            match=match,
            onsite_MHz=-np.asarray(data.detunings, dtype=float),
            fft_resolution_MHz=float(data.spectrum.fft_resolution_MHz),
        ))

    def recorded_theory_mismatch_MHz(self):
        """-> {realization: max |rebuilt - recorded| theory level, in MHz}.

        Compares each analyzed part's theory levels with the levels its record
        saved at acquisition (``recorded_theory_energies_MHz``). Parts that are
        not analyzed yet, or records without saved levels, are left out.
        """
        mismatch = {}
        for record, part in zip(self.realizations, self.children):
            recorded = record.get("recorded_theory_energies_MHz")
            if recorded is None or "spectrum" not in part.data:
                continue
            rebuilt = np.asarray(part.data.spectrum.energies_MHz, dtype=float)
            mismatch[record["realization"]] = float(np.max(np.abs(rebuilt - np.asarray(recorded, dtype=float))))
        return mismatch

    def display(self, gap_ratio_bins=15):
        """Pooled gap-ratio histogram, realization means; the SFF if complete."""
        if "theory" not in self.data:
            self.analyze()
        data = self.data
        panels = 3 if data.form_factor is not None else 2
        fig, axes = plt.subplots(1, panels, figsize=(6.2 * panels, 4.6),
                                 constrained_layout=True)
        edges = np.linspace(0.0, 1.0, gap_ratio_bins + 1)
        axis = axes[0]
        if data.measured is not None:
            axis.hist(data.measured.pooled, bins=edges, density=True, alpha=0.35,
                      color="black", edgecolor="black",
                      label=f"measured: n={len(data.measured.pooled)}, "
                            f"mean={np.mean(data.measured.pooled):.3f}")
        axis.hist(data.theory.pooled, bins=edges, density=True, histtype="step",
                  linewidth=2, color="tab:green",
                  label=f"theory: n={len(data.theory.pooled)}, "
                        f"mean={np.mean(data.theory.pooled):.3f}")
        ratio = np.linspace(0.0, 1.0, 1000)
        axis.plot(ratio, mbr_disorder.poisson_pdf(ratio), color="tab:blue", lw=2,
                  label="Poisson")
        axis.plot(ratio, mbr_disorder.goe_pdf(ratio), color="tab:orange", lw=2,
                  label="GOE")
        axis.set(xlim=(0, 1), xlabel=r"adjacent-gap ratio $\tilde r$",
                 ylabel="probability density",
                 title=f"pooled level statistics, D={data.dimension}, trim={data.trim_count}")
        axis.legend()

        axis = axes[1]
        labels = data.theory.realizations
        x = {label: i for i, label in enumerate(labels)}
        axis.scatter(range(len(labels)), data.theory.realization_means,
                     color="tab:green", label="theory")
        if data.measured is not None:
            axis.scatter([x[label] for label in data.measured.realizations],
                         data.measured.realization_means, color="black", marker="x",
                         s=70, label="measured")
            axis.errorbar(len(labels), data.measured.mean, yerr=data.measured.sem,
                          fmt="D", capsize=4, color="tab:red",
                          label=f"measured mean={data.measured.mean:.3f} "
                                f"+/- {data.measured.sem:.3f}")
        axis.axhline(mbr_disorder.POISSON_MEAN, color="tab:blue", ls="--",
                     label=f"Poisson mean={mbr_disorder.POISSON_MEAN:.3f}")
        axis.axhline(mbr_disorder.GOE_MEAN, color="tab:orange", ls="--",
                     label=f"GOE mean={mbr_disorder.GOE_MEAN:.3f}")
        axis.set_xticks(list(range(len(labels) + 1)),
                        [f"r={label}" for label in labels] + ["mean"])
        axis.set(ylim=(0, 1), ylabel=r"mean $\langle\tilde r\rangle$",
                 title="realization means")
        axis.legend(fontsize="small")

        if data.form_factor is not None:
            axis = axes[2]
            axis.semilogy(data.form_factor.time_us, data.form_factor.sff_normalized, "k.-")
            axis.set(xlabel="time (us)", ylabel=r"$\langle|\mathrm{Tr}\,U|^2\rangle / D^2$",
                     title=f"spectral form factor, {len(self.children)} realizations")
        return fig

    def display_levels(self, realization, match_tolerance_bins=None, xlim_kHz=None):
        """Measured poles against theory levels for one realization, matches joined.

        ``match_tolerance_bins`` re-matches at another tolerance; by default
        the match of ``analyze`` is shown.
        """
        if "theory" not in self.data:
            self.analyze()
        found = [r for r in self.data.realizations if r.realization == realization]
        if not found:
            raise KeyError(f"r={realization} is not in this ensemble")
        record = found[0]
        if "error" in record:
            raise RuntimeError(f"r={realization} analysis failed: {record.error}")
        match = record.match
        if match_tolerance_bins is not None:
            match = mbr_disorder.match_levels(
                record.poles_MHz, record.theory_levels_MHz,
                match_tolerance_bins * record.fft_resolution_MHz)
        poles_kHz = 1e3 * record.poles_MHz
        theory_kHz = 1e3 * record.theory_levels_MHz
        fig, axis = plt.subplots(figsize=(13.0, 4.2), constrained_layout=True)
        axis.vlines(poles_kHz, -0.6, -0.1, color="black", lw=1.5)
        axis.vlines(theory_kHz, 0.1, 0.6, color="tab:green", lw=1.5)
        for pole_row, theory_row in zip(match.pole_rows, match.theory_rows):
            axis.plot([poles_kHz[pole_row], theory_kHz[theory_row]], [-0.1, 0.1],
                      color="tab:gray", lw=0.8)
        if xlim_kHz is not None:
            axis.set_xlim(*xlim_kHz)
        axis.set_ylim(-0.75, 0.75)
        axis.set_yticks([-0.35, 0.35], ["experiment", "theory"])
        axis.grid(axis="x", alpha=0.2)
        axis.set(xlabel="level (kHz)",
                 title=f"r={realization}: {len(poles_kHz)} poles, matched "
                       f"{match.matched_count}/{len(theory_kHz)} within "
                       f"{1e3 * match.tolerance_MHz:.3f} kHz")
        return fig

    # -- persistence ------------------------------------------------------

    def calibration_manifest(self):
        if self.calibration is None:
            return None
        return self.calibration.manifest_path

    def manifest_parameters(self):
        return dict(realizations=self.realizations,
                    analysis_settings=self.data.get("analysis_settings", {}),
                    readout_refit={str(record['realization']): part.data.get('readout_refit', [])
                                   for record, part in zip(self.realizations,
                                       getattr(self, '_analyzed_parts', self.children))})

    def assembled_arrays(self):
        data = self.data
        analyzed = {r.realization: r for r in data.realizations if "error" not in r}
        labels = [record["realization"] for record in self.realizations]
        dimension = data.dimension
        width = max([dimension] + [len(r.poles_MHz) for r in analyzed.values()])
        ratio_width = max(1, dimension - 2 * data.trim_count - 2)

        def padded(values, size):
            row = np.full(size, np.nan)
            if values is not None:
                row[:len(values)] = values
            return row

        arrays = dict(
            realization=np.asarray(labels, dtype=int),
            detunings=np.asarray([part.detunings for part in self.children], dtype=float),
            levels_MHz=np.asarray([padded(analyzed[l].poles_MHz if l in analyzed else None,
                                          width) for l in labels]),
            theory_levels_MHz=np.asarray([padded(analyzed[l].theory_levels_MHz
                                                 if l in analyzed else None, dimension)
                                          for l in labels]),
            measured_gap_ratios=np.asarray([padded(analyzed[l].measured_ratios
                                                   if l in analyzed else None, ratio_width)
                                            for l in labels]),
            theory_gap_ratios=np.asarray([padded(analyzed[l].theory_ratios
                                                 if l in analyzed else None, ratio_width)
                                          for l in labels]),
        )
        if data.form_factor is not None:
            arrays.update(trace_U=data.form_factor.trace, sff=data.form_factor.sff,
                          time_us=data.form_factor.time_us)
        arrays.update(self._part_arrays(analyzed, labels))
        return arrays

    def _part_arrays(self, analyzed, labels):
        """The arrays of each part (realization, row, ...), padded: the spectrum stages of each
        realization in this ensemble's analysis frame (``MBRSpectrumExperiment.data_from_saved``
        rebuilds them), the Matrix Pencil fit, and the level match."""
        parts = getattr(self, "_analyzed_parts", self.children)
        rows = max(len(part.data.reconstruction.occupations) for part in parts)
        cycles = len(parts[0].data.reconstruction.cycles)
        count, modes = len(parts), len(parts[0].data.reconstruction.occupations[0])

        def stack(get, shape, dtype=float, fill=np.nan):
            out = np.full((count, *shape), fill, dtype=dtype)
            for index, part in enumerate(parts):
                value = np.asarray(get(part))
                out[(index, *[slice(0, n) for n in value.shape])] = value
            return out

        played = lambda part: [part.data.saved_correction["phase_by_occupation"][tuple(o)]
                               for o in part.data.acquired_reconstruction.occupations]
        arrays = dict(
            part_rows=np.asarray([len(part.data.reconstruction.occupations) for part in parts]),
            part_occupations=stack(lambda part: part.data.reconstruction.occupations, (rows, modes),
                                   int, -1),
            part_cycles=np.asarray(parts[0].data.reconstruction.cycles),
            part_acquired_A=stack(lambda part: part.data.acquired_reconstruction.A, (rows, cycles), complex),
            part_A=stack(lambda part: part.data.reconstruction.A, (rows, cycles), complex),
            part_theory_A=stack(lambda part: part.data.spectrum.theory_A, (rows, cycles), complex),
            part_played_phase_per_cycle_deg=stack(played, (rows,)),
            part_couplings_MHz=stack(lambda part: part.data.hardware.couplings_MHz, (modes - 1,)),
            part_floquet_cycle_us=np.asarray([part.data.hardware.floquet_cycle_us for part in parts]),
            part_hardware_kerr_MHz=np.asarray([part.data.hardware.physical_kerr_MHz for part in parts]),
            part_kerr_MHz=np.asarray([part.data.spectrum.physical_kerr_MHz for part in parts]),
            part_fft_resolution_MHz=np.asarray([part.data.spectrum.fft_resolution_MHz for part in parts]),
        )
        if all("matrix_pencil" in part.data for part in parts):
            arrays["part_mpm_fitted_A"] = stack(
                lambda part: part.data.matrix_pencil.fit.fitted_return, (rows, cycles), complex)
        acquired = [part.data.acquired_reconstruction for part in parts]
        if all("Pe" in a for a in acquired):
            phases = len(acquired[0].ramsey_phases)
            arrays.update(
                part_ramsey_phases=np.asarray(acquired[0].ramsey_phases),
                part_avgi=stack(lambda part: part.data.acquired_reconstruction.avgi, (rows, cycles, phases)),
                part_Pe=stack(lambda part: part.data.acquired_reconstruction.Pe, (rows, cycles, phases)),
                part_readout_Ig=stack(lambda part: part.data.acquired_reconstruction.readout_Ig, (rows,)),
                part_readout_Ie=stack(lambda part: part.data.acquired_reconstruction.readout_Ie, (rows,)),
                part_reps=stack(lambda part: part.data.acquired_reconstruction.reps, (rows,), int, 0))
        dimension = self.data.dimension
        arrays.update(
            match_pole_rows=np.asarray([np.pad(analyzed[l].match.pole_rows, (0, dimension - analyzed[l].match.matched_count), constant_values=-1)
                                        if l in analyzed else np.full(dimension, -1) for l in labels]),
            match_theory_rows=np.asarray([np.pad(analyzed[l].match.theory_rows, (0, dimension - analyzed[l].match.matched_count), constant_values=-1)
                                          if l in analyzed else np.full(dimension, -1) for l in labels]),
            match_tolerance_MHz=np.asarray([analyzed[l].match.tolerance_MHz if l in analyzed else np.nan
                                            for l in labels]))
        return arrays

    @classmethod
    def from_h5file(cls, path):
        """-> the ensemble from its top-level HDF5 alone, with ``data`` as ``analyze()`` leaves it.

        Per realization: the poles and theory levels as saved; the level match, the gap ratios,
        the pooled statistics and the form factor are computed again and checked against the
        saved ones. ``data.parts`` holds each part's spectrum ``data``
        (``MBRSpectrumExperiment.data_from_saved``) where the file has the part arrays (a
        rebuild since 2026-12-09). The flat saved arrays stay in ``saved``.
        """
        self = super().from_h5file(path)
        saved, attrs = self.data, self.attrs
        self.saved = saved
        self.realizations = list(self.parameters.get("realizations") or [])
        settings = dict(self.parameters.get("analysis_settings") or {})
        trim, dimension = int(attrs["trim_count"]), int(attrs["dimension"])
        records, measured_ratios, theory_ratios, failures = [], {}, {}, {}
        for index, label in enumerate(np.asarray(saved["realization"]).tolist()):
            poles = saved["levels_MHz"][index]
            poles = poles[np.isfinite(poles)]
            theory = saved["theory_levels_MHz"][index]
            theory = theory[np.isfinite(theory)]
            if not len(theory):
                records.append(AttrDict(realization=label, error="not analyzed (saved levels are NaN)"))
                continue
            if "match_tolerance_MHz" in saved:
                tolerance = float(saved["match_tolerance_MHz"][index])
            else:
                tolerance = None
            record = AttrDict(dict(realization=label, dimension=int(len(theory)), poles_MHz=poles,
                                   theory_levels_MHz=theory,
                                   onsite_MHz=-np.asarray(saved["detunings"][index], dtype=float)))
            if tolerance is not None:
                record.match = mbr_disorder.match_levels(poles, theory, tolerance)
                saved_rows = saved["match_pole_rows"][index]
                if not np.array_equal(record.match.pole_rows, saved_rows[saved_rows >= 0]):
                    raise ValueError(f"{path}: r={label}: the level match differs from the saved one")
                record.fft_resolution_MHz = float(saved["part_fft_resolution_MHz"][index])
            record.theory_ratios = mbr_disorder.adjacent_gap_ratios(theory, trim)
            theory_ratios[label] = record.theory_ratios
            try:
                record.measured_ratios = mbr_disorder.adjacent_gap_ratios(poles, trim)
                measured_ratios[label] = record.measured_ratios
            except ValueError as error:
                record.measured_ratios = None
                failures[label] = f"{len(poles)} poles: {error}"
            for name, values in (("measured_gap_ratios", record.measured_ratios),
                                 ("theory_gap_ratios", record.theory_ratios)):
                row = saved[name][index]
                if values is not None and not np.allclose(values, row[np.isfinite(row)]):
                    raise ValueError(f"{path}: r={label}: {name} differ from the saved ones")
            records.append(record)
        data = AttrDict(dict(
            realizations=records, dimension=dimension, trim_count=trim,
            edge_fraction=settings.get("edge_fraction"),
            theory=mbr_disorder.pooled_statistics(theory_ratios),
            measured=mbr_disorder.pooled_statistics(measured_ratios) if measured_ratios else None,
            ratio_failures=failures, analysis_settings=settings, form_factor=None))
        if not np.isclose(data.theory.mean, float(attrs["theory_mean_gap_ratio"])):
            raise ValueError(f"{path}: the pooled theory mean differs from the saved one")
        if "sff" in saved:
            trace = np.asarray(saved["trace_U"])
            data.form_factor = AttrDict(dict(trace=trace, sff=np.asarray(saved["sff"]),
                                             sff_normalized=np.asarray(saved["sff"]) / dimension ** 2,
                                             dimension=dimension, time_us=np.asarray(saved["time_us"])))
        data.parts = cls._parts_from_saved(saved, attrs, path) if "part_A" in saved else []
        self.data = data
        return self

    @staticmethod
    def _parts_from_saved(saved, attrs, path):
        """-> each part's spectrum ``data`` from the stacked part arrays."""
        parts = []
        labels = attrs.get("mode_labels") or None
        for index, rows in enumerate(np.asarray(saved["part_rows"]).tolist()):
            flat = dict(occupations=saved["part_occupations"][index, :rows],
                        cycles=saved["part_cycles"],
                        acquired_A=saved["part_acquired_A"][index, :rows],
                        A=saved["part_A"][index, :rows],
                        theory_A=saved["part_theory_A"][index, :rows],
                        couplings_MHz=saved["part_couplings_MHz"][index],
                        detunings=saved["detunings"][index],
                        played_phase_per_cycle_deg=saved["part_played_phase_per_cycle_deg"][index, :rows])
            if "part_Pe" in saved:
                flat.update(ramsey_phases=saved["part_ramsey_phases"],
                            avgi=saved["part_avgi"][index, :rows], Pe=saved["part_Pe"][index, :rows],
                            readout_Ig=saved["part_readout_Ig"][index, :rows],
                            readout_Ie=saved["part_readout_Ie"][index, :rows],
                            reps=saved["part_reps"][index, :rows])
            occupations = flat["occupations"]
            part_attrs = dict(floquet_cycle_us=float(saved["part_floquet_cycle_us"][index]),
                              hardware_kerr_MHz=float(saved["part_hardware_kerr_MHz"][index]),
                              physical_kerr_MHz=float(saved["part_kerr_MHz"][index]),
                              photon_number=int(np.sum(occupations[0])),
                              mode_labels=labels or ["M1"] + [f"S{i}" for i in range(1, len(occupations[0]))],
                              phase_frame=attrs.get("phase_frame"),
                              cycle_branches=[])
            data = MBRSpectrumExperiment.data_from_saved(flat, part_attrs, where=f"{path}, part {index}")
            if "part_mpm_fitted_A" in saved:
                data.mpm_fitted_A = saved["part_mpm_fitted_A"][index, :rows]
            parts.append(data)
        return parts

    @staticmethod
    def rebuild_settings(saved):
        """-> the ``analyze()`` keywords that made a saved file (from its manifest's
        ``analysis_settings``), for ``tools/rebuild_assembled.py``. A failed realization is
        recorded, not fatal, as in the conversion (``tools/migrate_mbr_jobs.py``)."""
        settings = dict(saved.parameters["analysis_settings"])
        settings.pop("readout_refit", None)
        return dict(settings, on_error="skip")

    def stage_figures(self):
        """-> [(name, caption, figure)] of the stages in ``data`` (vault notes)."""
        from experiments.qsim.mbr_stage_figures import disorder_stage_figures
        return disorder_stage_figures(self)

    def stage_provenance(self):
        """-> one Markdown line on the settings of the stages, for the vault note."""
        settings = self.data.analysis_settings
        return (f"Frame `{settings.get('phase_frame')}`, Matrix Pencil per part, a pole matches a "
                f"level within {settings.get('match_tolerance_bins')} FFT bins, "
                f"{self.data.trim_count} levels cut at each edge, "
                f"{len(self.data.realizations)} realizations.")

    def assembled_attrs(self):
        data = self.data
        return dict(
            dimension=int(data.dimension),
            trim_count=int(data.trim_count),
            phase_frame=str(data.analysis_settings.get("phase_frame")),
            mode_labels=list(getattr(self, "_analyzed_parts", self.children)[0].data.mode_labels),
            theory_mean_gap_ratio=float(data.theory.mean),
            measured_mean_gap_ratio=(float(data.measured.mean)
                                     if data.measured is not None else float("nan")),
            measured_sem_gap_ratio=(float(data.measured.sem)
                                    if data.measured is not None else float("nan")),
        )

    def _child_files(self):
        """-> the parts' manifests; every part must be saved first."""
        unsaved = [record["realization"] for record, part
                   in zip(self.realizations, self.children) if part.manifest_path is None]
        if unsaved:
            raise ValueError(f"save() the Spectrum parts of realizations {unsaved} first")
        return [part.manifest_path for part in self.children]

    @classmethod
    def _load_children(cls, manifest):
        return [cls.child_class.from_manifest(path)
                for path in manifest["raw_files"]]

    @classmethod
    def _from_manifest_kwargs(cls, manifest, path):
        from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment

        kwargs = dict(realizations=manifest["parameters"]["realizations"])
        calibration = manifest.get("calibration_manifest")
        if calibration:
            kwargs["calibration"] = MBRCalibrationSetExperiment.from_manifest(calibration)
        return kwargs


# --------------------------------------------------------------------------
# Planning a diagonal-disorder campaign (the 7-1 campaign, cells 323-334 of
# jonginn's qsim_experiments.ipynb). Moved here from
# notebook_helpers/mbr_disorder_campaign.py in MBR redesign step 9.
#
# Per realization: a random zero-mean detuning direction, the fixed-N theory
# at those detunings, and a max-min LDOS selection of which diagonal traces to
# measure. The numerics are fitting.qsim.mbr_disorder.
#
# On purpose, unlike the old code: the correction played on the pulse is the
# calibration set's own (``phase_correction``, at the calibration jobs' Kerr);
# the old code rebuilt it at the campaign's self-Kerr. The analysis applies the
# campaign's Kerr in the manual-Kerr frame, which undoes the played correction
# first, so the analyzed data do not depend on this.
# --------------------------------------------------------------------------

@dataclass
class DiagDisorderConfig:
    """Full-basis RMS campaign; historical 7-1 is an explicit compatibility mode."""

    N: int = 3
    realization_count: int = 20
    strength_kHz: float = 50.0
    master_seed: int = 20260816
    # New campaigns measure every state; custom subsets are explicit and never
    # selected from predicted visibility. 'theory' only reproduces old 7-1 plans.
    state_selection: str = "full"
    occupations: Optional[list] = None
    selected_states: int = 10
    normalization: str = "rms"
    max_cycle: int = 200
    min_time_points: int = 100
    nyquist_margin: float = 1.35
    reps: int = 1200
    batch_size: int = 1
    edge_fraction: float = 0.10
    gap_ratio_bins: int = 15
    match_tolerance_bins: float = 1.5
    require_complete_match: bool = False

    # None uses `best_self_kerr_kHz` of `plan_diagonal_disorder` when given,
    # then the signed Kerr saved with the phase-calibration jobs.
    self_kerr_kHz: Optional[float] = None

    # Add only occupations whose calibration phase needs a nonzero 180-deg
    # branch.
    branch_overrides: dict = field(default_factory=dict)


def plan_diagonal_disorder(calibration, swap_stors, config=None, best_self_kerr_kHz=None):
    """Plan the realizations and the cycle grid (cell 325). Submits nothing.

    ``calibration`` is the `MBRCalibrationSetExperiment` the campaign runs
    with; its jobs give the Floquet cycle time, couplings and Kerr.
    ``best_self_kerr_kHz`` is a fitted Kerr (for example
    `MBRSpectrumExperiment.fit_self_kerr`); ``config.self_kerr_kHz`` wins over it.

    Returns AttrDict with ``realizations`` (one record per realization, the
    records `MBRDisorderEnsembleExperiment` keeps), ``theory`` ({realization:
    Hamiltonian}), the ``grid`` (see :func:`fitting.qsim.mbr_disorder.cycle_grid`),
    ``cycles``, ``self_kerr_kHz``, ``kerr_source``, ``total_jobs`` and
    ``estimated_hours``.
    """
    config = config or DiagDisorderConfig()
    if config.state_selection not in ("full", "custom", "theory"):
        raise ValueError("state_selection must be 'full', 'custom' or 'theory'")
    if config.realization_count < 1:
        raise ValueError("realization_count must be positive")
    if config.occupations is not None and config.state_selection != "custom":
        raise ValueError("occupations requires state_selection='custom'")
    if "phase_mod180" not in calibration.data:
        calibration.analyze()
    hardware = calibration.data.hardware
    if config.self_kerr_kHz is not None:
        self_kerr_kHz, kerr_source = float(config.self_kerr_kHz), "config.self_kerr_kHz"
    elif best_self_kerr_kHz is not None:
        self_kerr_kHz, kerr_source = float(best_self_kerr_kHz), "best_self_kerr_kHz"
    else:
        self_kerr_kHz = 1e3 * float(hardware.physical_kerr_MHz)
        kerr_source = "phase-calibration jobs"
    self_kerr_MHz = 1e-3 * self_kerr_kHz
    swap_stors = [int(stor) for stor in swap_stors]
    mode_count = len(swap_stors) + 1

    realizations, theory = [], {}
    for realization in range(config.realization_count):
        seed = config.master_seed + realization
        direction = mbr_disorder.disorder_direction(
            seed, len(swap_stors), normalization=config.normalization)
        # The analyzer Hamiltonian uses onsite = -detunings.
        onsite_MHz = 1e-3 * config.strength_kHz * direction
        hamiltonian = fixed_n_hamiltonian(config.N, mode_count, -onsite_MHz,
                                          hardware.couplings_MHz, self_kerr_MHz)
        basis = [tuple(o) for o in hamiltonian.fock_basis]
        if config.state_selection == "theory":
            rows, floor, coverage = mbr_disorder.select_diagonal_rows(
                hamiltonian.basis_eigenstate_weights, config.selected_states)
        else:
            if config.state_selection == "full":
                rows = list(range(len(basis)))
            else:
                requested = config.occupations or []
                if not requested or any(tuple(o) not in basis for o in requested):
                    raise ValueError("custom occupations must belong to the fixed-N basis")
                rows = [basis.index(tuple(o)) for o in requested]
                if len(set(rows)) != len(rows):
                    raise ValueError("custom occupations must be unique")
            coverage = np.max(hamiltonian.basis_eigenstate_weights[rows], axis=0)
            floor = float(np.min(coverage))
        realizations.append(dict(
            realization=realization,
            seed=int(seed),
            strength_kHz=float(config.strength_kHz),
            normalization=config.normalization,
            state_selection=config.state_selection,
            direction=direction.tolist(),
            onsite_MHz=onsite_MHz.tolist(),
            selected_occupations=[list(hamiltonian.fock_basis[row]) for row in rows],
            selection_floor=float(floor),
            self_kerr_kHz=self_kerr_kHz,
        ))
        theory[realization] = hamiltonian

    max_abs_energy_MHz = max(np.max(np.abs(h.energies_MHz)) for h in theory.values())
    grid = mbr_disorder.cycle_grid(max_abs_energy_MHz, hardware.floquet_cycle_us,
                                   config.max_cycle, config.min_time_points,
                                   config.nyquist_margin)
    total_jobs = sum(len(record["selected_occupations"]) for record in realizations)
    # The old estimate: 3.76 s per cycle point per (occupation, analyzer
    # phase) job at 1200 reps. A new job holds both analyzer phases.
    estimated_hours = (2 * total_jobs * len(grid.cycles) * 3.76
                       * (config.reps / 1200.0) / 3600.0)

    print(f"diagonal disorder: N={config.N}, realizations={config.realization_count}, "
          f"jobs={total_jobs}")
    print(f"cycles=0:{config.max_cycle}:{grid.step}, points={len(grid.cycles)}, "
          f"Nyquist={1e3 * grid.nyquist_MHz:.3f} kHz, "
          f"FFT resolution={1e3 * grid.fft_resolution_MHz:.3f} kHz")
    print(f"signed M1 self-Kerr={self_kerr_kHz:.3f} kHz ({kerr_source})")
    print(f"estimated spectroscopy time={estimated_hours:.1f} h "
          "(single-shot recalibrations add time)")
    for record in realizations:
        print(f"r={record['realization']} seed={record['seed']} | "
              f"leaf onsite={np.round(1e3 * np.asarray(record['onsite_MHz']), 3)} kHz")
        print("  diagonal occupations:",
              [tuple(o) for o in record["selected_occupations"]])

    return AttrDict(dict(
        realizations=realizations,
        theory=theory,
        grid=grid,
        cycles=grid.cycles,
        self_kerr_kHz=self_kerr_kHz,
        kerr_source=kerr_source,
        total_jobs=int(total_jobs),
        estimated_hours=float(estimated_hours),
    ))


def realization_spectrum(plan, record, calibration, campaign, config=None):
    """-> the `MBRSpectrumExperiment` that acquires one planned realization.

    Its jobs play the realization's detunings (``-onsite_MHz``) and the
    calibration set's correction with ``config.branch_overrides``. The
    calibration set must be saved, so each job records its manifest.
    """
    config = config or DiagDisorderConfig()
    return MBRSpectrumExperiment(
        record["selected_occupations"], plan.cycles, campaign.modes,
        calibration=calibration, cycle_branches=dict(config.branch_overrides),
        detunings=(-np.asarray(record["onsite_MHz"])).tolist(),
        sync_cycles=campaign.sync_cycles, reps=config.reps,
        realization_record=record,
        notes=f"diagonal disorder r={record['realization']} seed={record['seed']}")


def analyze_diagonal_disorder(ensemble, plan, config=None, on_error="raise"):
    """The 7-1 analysis (cells 332-334) of an ensemble of planned realizations.

    Manual-Kerr frame at the plan's Kerr, Matrix Pencil with the 7-1 settings
    (the ensemble's defaults), theory from each part. With
    ``config.require_complete_match`` an incomplete theory match raises.
    Returns the ensemble's data.
    """
    config = config or DiagDisorderConfig()
    data = ensemble.analyze(
        phase_frame="manual_kerr",
        manual_kerr_MHz=1e-3 * plan.self_kerr_kHz,
        cycle_branches=dict(config.branch_overrides),
        match_tolerance_bins=config.match_tolerance_bins,
        edge_fraction=config.edge_fraction,
        on_error=on_error,
    )
    if config.require_complete_match:
        incomplete = [r.realization for r in data.realizations
                      if "error" in r or not r.match.complete]
        if incomplete:
            raise RuntimeError(f"incomplete theory-pole match for realizations {incomplete}")
    return data
