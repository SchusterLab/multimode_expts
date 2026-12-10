"""Sequential disorder-ensemble AGP norms and measured metric tensors.

Each initial Fock state is prepared once per realization and evolution time.
The original disorder patterns survive at W = 0. Metric estimation uses only
the measured labels, matched readout calibration and the time-domain kernel;
closed-system predictions are separate comparison arrays.
"""
from copy import deepcopy
from pathlib import Path
import warnings

import h5py
import matplotlib.pyplot as plt
import numpy as np
from slab import AttrDict

from experiments.characterization_runner import json_plain
from experiments.assembled_data import decoded_attrs, read_assembled_h5
from experiments.data_paths import DataPathError, locate
from experiments.qsim.agp import direction_sector, rms_khz
from experiments.qsim.agp_ensemble import (
    CentralBosonAGPEnsembleDisorderScan,
    CentralBosonAGPEnsembleExperiment,
)
from experiments.qsim.agp_ensemble_display import (
    sequential_agp_display,
    sequential_population_display,
    sequential_traces_display,
)
from experiments.qsim.fock_population_sequential_ensemble import (
    FockPopulationSequentialEnsembleExperiment,
)
from experiments.qsim.fock_population import FockPopulationSetExperiment, assembled_from_h5file
from fitting import plot_style
from fitting.qsim.agp import (agp_kernel_weights, cosine_transform_weights, spectrum_frequencies_khz,
                              subtract_background)
from fitting.qsim.agp_metric import (
    _eigensystem, _integrate_correlations, background_subtracted_metric, ensemble_agp_metric,
)
from theory.qsim.agp_ensemble import ensemble_dc, ensemble_metric_prediction


def resolve_disorder_patterns(detunings_mhz, disorder_khz, patterns):
    """Preserve supplied patterns, including when every actual detuning is zero."""
    detunings = np.asarray(detunings_mhz, dtype=float)
    if patterns is None:
        if disorder_khz == 0:
            raise ValueError("W = 0 needs the original disorder_patterns to define the W direction")
        patterns = 1000 * detunings / disorder_khz
    patterns = np.asarray(patterns, dtype=float)
    if patterns.shape != detunings.shape or not np.allclose(
            disorder_khz * patterns / 1000, detunings, rtol=0, atol=1e-12):
        raise ValueError("Disorder patterns must match the ordered detuning table at the supplied W")
    return patterns.tolist()


def validate_sequential_ensemble_readouts(directions, readout_modes):
    """Require every selected AGP probe to have an acquired readout mode."""
    if any(direction not in readout_modes for direction in directions):
        raise ValueError("AGP readout modes must be included in ro_stors")


def validate_sequential_ensemble_children(children, read_modes, patterns):
    """Prevent averaging different mode orders, pattern identities or calibrations."""
    first_matrices = children[0].data.get("multiparity_confusion_matrices")
    for child in children:
        if list(child.data["ro_stors"]) != read_modes:
            raise ValueError("Sequential ensemble JOBs must share the same ro_stors order")
        if not np.array_equal(child.data["disorder_patterns"], patterns):
            raise ValueError("Sequential ensemble JOBs must share the original disorder_patterns")
        if not np.array_equal(child.data.get("multiparity_confusion_matrices"), first_matrices):
            raise ValueError("Sequential ensemble JOBs must share the per-step confusion matrices")


def sequential_calibration_counts(child):
    """Read recorded per-step calibration counts without changing any source file."""
    calibration = child.cfg.expt.get("multiparity_confusion_matrices")
    if isinstance(calibration, dict):
        if "calibration_shot_counts" in calibration:
            return np.asarray(calibration["calibration_shot_counts"])
        calibration = calibration.get("fname")
    if not calibration:
        return None
    try:
        path = locate(calibration)
    except DataPathError:
        path = None
    if path is not None and path.is_file():
        with h5py.File(path, "r") as handle:
            return np.asarray(handle["calibration_shot_counts"][()])
    warnings.warn("Sequential calibration counts not found; calibration uncertainty is excluded.",
                  stacklevel=2)
    return None


class CentralBosonAGPSequentialEnsembleExperiment(CentralBosonAGPEnsembleExperiment):
    """One W and an occupation union, with a single ensemble parent.

    Occupation setup is copied and adapted from
    CentralBosonAGPSequentialExperiment.__init__ to avoid diamond inheritance.
    Its stateless plotting method is delegated
    explicitly rather than inheriting a second AGP Experiment hierarchy.
    """

    child_class = FockPopulationSequentialEnsembleExperiment
    # What ``analyze()`` reads from the jobs (``_population_data``), and the recorded values;
    # the HDF5 of a W holds them all, so a W analyzes from that one file (``from_h5file``).
    POPULATION_KEYS = ("occupations", "ro_stor", "swap_stors", "cycles", "direction",
                       "disorder_khz", "photon_sector_number", "sector_dimension", "time_us",
                       "disorder_detunings_mhz", "disorder_frequency_words", "realization_indices",
                       "readout_labels", "herald_keep", "n_err", "n2_err", "shot_counts",
                       "n_mean", "n2_mean", "n_mean_corrected", "n2_mean_corrected",
                       "shot_realization_indices", "disorder_seed", "directions", "ro_stors",
                       "disorder_patterns")
    # saved key -> the key of ``frozen_inputs`` (``CentralBosonAGPExperiment._frozen``).
    RECORDED_KEYS = dict(couplings_mhz="recorded_couplings_mhz",
                         recorded_kerr_mhz="recorded_kerr_mhz",
                         multiparity_confusion_matrices="multiparity_confusion_matrices",
                         calibration_shot_counts="calibration_shot_counts")

    def __init__(self, photon_sector_number, direction, swap_stors, cycles,
                 disorder_detunings_mhz, calibration=None, disorder_khz=None,
                 disorder_seed=None, notes="", ro_stors=None, disorder_patterns=None):
        """Copy/adapt the sequential constructor's union to avoid diamond inheritance."""
        swap_stors = list(swap_stors)
        self.photon_sector_number = int(photon_sector_number)
        self.directions = ([int(direction)] if isinstance(direction, (int, np.integer))
                           else [int(mode) for mode in direction])
        self.direction = self.directions
        self.ro_stor = None
        if ro_stors is None:
            self.ro_stors = [0, *swap_stors]
        elif isinstance(ro_stors, (int, np.integer)):
            self.ro_stors = [int(ro_stors)]
        else:
            self.ro_stors = [int(mode) for mode in ro_stors]
        validate_sequential_ensemble_readouts(self.directions, self.ro_stors)
        self.readout_calibration = str(calibration) if isinstance(calibration, Path) else json_plain(calibration)
        occupations = set()
        for selected_direction in self.directions:
            occupations.update(tuple(occupation) for occupation in direction_sector(
                self.photon_sector_number, swap_stors, selected_direction))
        # Actual detunings are supplied by the DMEM table, not this static field.
        FockPopulationSetExperiment.__init__(
            self, [(occupation, self.ro_stors[0]) for occupation in sorted(occupations)],
            cycles, swap_stors, [0.] * len(swap_stors), notes=notes)
        self.disorder_detunings_mhz = np.asarray(disorder_detunings_mhz, dtype=float).tolist()
        self.disorder_khz = (rms_khz(self.disorder_detunings_mhz) if disorder_khz is None
                             else float(disorder_khz))
        self.disorder_patterns = resolve_disorder_patterns(
            self.disorder_detunings_mhz, self.disorder_khz, disorder_patterns)
        self.disorder_seed = disorder_seed

    def job_overrides(self):
        """Reuse one DMEM table and pattern order across every prepared state."""
        overrides = super().job_overrides()
        for override in overrides:
            override.update(ro_stors=self.ro_stors.copy(), multiparity_confusion_matrix=None,
                            multiparity_confusion_matrices=deepcopy(self.readout_calibration),
                            disorder_patterns=deepcopy(self.disorder_patterns))
        return overrides

    @classmethod
    def from_children(cls, children, job_ids=(), notes="", direction=None,
                      disorder_khz=None, ro_stors=None, disorder_patterns=None):
        children = list(children)
        first = children[0]
        expt = first.cfg.expt
        part = cls(sum(expt.occupations), direction, expt.swap_stors,
                   expt.floquet_cycles, first.data["disorder_detunings_mhz"],
                   calibration=expt.get("multiparity_confusion_matrices"),
                   disorder_khz=disorder_khz, disorder_seed=expt.get("disorder_seed"),
                   notes=notes, ro_stors=(first.data["ro_stors"].tolist()
                                         if ro_stors is None else ro_stors),
                   disorder_patterns=(first.data["disorder_patterns"]
                                      if disorder_patterns is None else disorder_patterns))
        part.children, part.job_ids = part._ordered(children, job_ids)
        return part

    def _population_data(self):
        if not self.children and self.frozen_inputs is not None:
            return {key: np.array(value) for key, value in self.frozen_inputs.items()
                    if key in self.POPULATION_KEYS}
        for child in self.children:
            if "n_err" not in child.data:
                child.analyze()
        data = super()._population_data()
        validate_sequential_ensemble_children(self.children, self.ro_stors,
                                             self.disorder_patterns)
        data.update(directions=np.asarray(self.directions), ro_stors=np.asarray(self.ro_stors),
                    disorder_patterns=np.asarray(self.disorder_patterns))
        for key in ("n_mean", "n2_mean", "n_mean_corrected", "n2_mean_corrected"):
            if key in self.children[0].data:
                data[key] = np.stack([child.data[key] for child in self.children])
        return data

    def analyze(self, mu=None, bootstrap_samples=300, seed=0, theory=True, kerr_mhz=None,
                background_start_us=None):
        """Reconstruct metrics; optionally add fitted-background K/W results.

        background_start_us fits late aggregate correlations and extrapolates
        the fitted exponential across the window. Original metrics are retained.
        """
        data = self._population_data()
        couplings_mhz = self.recorded_couplings_mhz()
        coupling_mhz = float(np.mean(np.abs(couplings_mhz)))
        default_mu = 1000 * coupling_mhz * (1 + len(self.swap_stors)) / data["sector_dimension"]
        cutoffs_khz = np.atleast_1d(np.asarray(default_mu if mu is None else mu, dtype=float))
        confusion_matrices, counts = self._readout_calibration()
        data.update(ensemble_agp_metric(
            data["time_us"], data["readout_labels"], data["herald_keep"], data["occupations"],
            self.swap_stors, self.ro_stors, self.directions, data["disorder_patterns"],
            cutoffs_khz, coupling_mhz, confusion_matrices=confusion_matrices,
            calibration_shots=counts, bootstrap_samples=bootstrap_samples, seed=seed))
        data.update(coupling_mhz=np.asarray(coupling_mhz), couplings_mhz=np.asarray(couplings_mhz),
                    mu_gld_khz=np.asarray(default_mu),
                    herald_acceptance=data["herald_keep"].mean(axis=-1))
        if background_start_us is not None:
            data.update(background_subtracted_metric(
                data["time_us"], data["C_metric"], cutoffs_khz, coupling_mhz, background_start_us))
        if confusion_matrices is not None:
            data["multiparity_confusion_matrices"] = np.asarray(confusion_matrices)
        if counts is not None:
            data["calibration_shot_counts"] = counts
        self.data = AttrDict(data)
        recorded_kerr = self.recorded_kerr_mhz()
        if recorded_kerr is not None:
            self.data["recorded_kerr_mhz"] = np.asarray(recorded_kerr)
        kerr = recorded_kerr if kerr_mhz is None else kerr_mhz
        if theory and kerr is not None:
            self._add_metric_prediction(couplings_mhz, kerr, cutoffs_khz)
        self.analysis = dict(mu_khz=cutoffs_khz.tolist(), bootstrap_samples=bootstrap_samples,
                             seed=seed, theory=theory, kerr_mhz=kerr,
                             measured_window_us=float(data["time_us"][-1]),
                             estimator="Finite measured-window kernel integral; no tail completion",
                             metric_coordinates="K and W in cyclic kHz; metric units kHz^-2",
                             ensemble="Original patterns weighted before accepted-shot averaging",
                             background_start_us=background_start_us,
                             background_model="Late aggregate A exp(-rate*t), extrapolated across the window",
                             background_uncertainty="Not propagated into background-subtracted metrics",
                             background_fit_failure="Use original component; fit-valid flag remains false",
                             uncertainty="Joint realization and shared calibration bootstrap")
        if "agp_metric_representative_storage" in data:
            self.analysis["representative_storage"] = int(data["agp_metric_representative_storage"])
        return self.data

    def _readout_calibration(self):
        """-> (confusion matrices or None, calibration shot counts or None) of the jobs."""
        if not self.children:
            frozen = self.frozen_inputs or {}
            matrices = frozen.get("multiparity_confusion_matrices")
            counts = frozen.get("calibration_shot_counts") if matrices is not None else None
            return matrices, counts
        matrices = self.children[0].data.get("multiparity_confusion_matrices")
        counts = sequential_calibration_counts(self.children[0]) if matrices is not None else None
        return matrices, counts

    @classmethod
    def from_h5file(cls, path):
        """-> this W from its HDF5 alone, no job files.

        The HDF5 of a W holds the single-shot labels and the recorded values
        (``POPULATION_KEYS``, ``RECORDED_KEYS``), so ``analyze()`` works with any
        settings, bootstrap errors too. ``data`` holds the saved analysis. A file
        without the labels gives the saved arrays only. Not set from the file: the
        readout calibration record of the plan (``job_overrides``, ``save``).
        """
        arrays, attrs = read_assembled_h5(path)
        if "readout_labels" not in arrays:
            return assembled_from_h5file(cls, path)
        seed = arrays.get("disorder_seed")
        part = cls(int(arrays["photon_sector_number"]), np.asarray(arrays["directions"]).tolist(),
                   np.asarray(arrays["swap_stors"]).tolist(), np.asarray(arrays["cycles"]).tolist(),
                   arrays["disorder_detunings_mhz"], disorder_khz=float(arrays["disorder_khz"]),
                   disorder_seed=None if seed is None else int(seed),
                   ro_stors=np.asarray(arrays["ro_stors"]).tolist(),
                   disorder_patterns=arrays["disorder_patterns"])
        part.frozen_inputs = {key: arrays[key] for key in cls.POPULATION_KEYS if key in arrays}
        part.frozen_inputs.update({name: arrays[key] for key, name in cls.RECORDED_KEYS.items()
                                   if key in arrays})
        part.data = AttrDict(arrays)
        part.attrs = decoded_attrs(attrs)
        part.analysis = part.attrs.get("analysis", {})
        part.fname = str(path)
        part.manifest_path = Path(path).with_name(attrs["manifest"]) if "manifest" in attrs else None
        return part

    def analyze_correlations(self, mu=None, background_start_us=None, theory=True, kerr_mhz=None):
        """Re-integrate saved correlations without raw children or bootstrap.

        Raw and background-subtracted metrics remain separate. Fits use the
        aggregate K/W correlator, not individual Fock rows or measured T1.
        New-cutoff and fitted-background uncertainties are not propagated.
        """
        data = self.data
        couplings = np.asarray(data["couplings_mhz"])
        coupling_mhz = float(np.mean(np.abs(couplings)))
        default_mu = 1000 * coupling_mhz * (1 + len(self.swap_stors)) / data["sector_dimension"]
        cutoffs = np.atleast_1d(np.asarray(default_mu if mu is None else mu, dtype=float))
        weights = np.array([agp_kernel_weights(data["time_us"], cutoff / 1000) for cutoff in cutoffs])
        metric = _integrate_correlations(weights, data["C_metric"])
        local_metric = _integrate_correlations(weights, data["C_metric_local"])
        scale = (1000 * coupling_mhz)**2
        local_agp = np.diagonal(local_metric, axis1=-2, axis2=-1).T * scale
        eigenvalues, eigenvectors = _eigensystem(metric)
        for name in list(data):
            if "theory" in name:
                data.pop(name)
        data.update(agp_mu=cutoffs, agp=local_agp, agp_err=np.full(local_agp.shape, np.nan),
                    coupling_mhz=np.asarray(coupling_mhz), mu_gld_khz=np.asarray(default_mu),
                    agp_metric=metric, agp_metric_err=np.full(metric.shape, np.nan),
                    agp_metric_scaled=metric * scale, agp_metric_scaled_err=np.full(metric.shape, np.nan),
                    agp_metric_local=local_metric, agp_metric_local_err=np.full(local_metric.shape, np.nan),
                    agp_metric_eigenvalues=eigenvalues, agp_metric_eigenvectors=eigenvectors)
        data.update(background_subtracted_metric(
            data["time_us"], data["C_metric"], cutoffs, coupling_mhz, background_start_us))
        kerr = data.get("recorded_kerr_mhz") if kerr_mhz is None else kerr_mhz
        if theory and kerr is not None:
            self._add_metric_prediction(couplings, float(kerr), cutoffs, correlations=False)
        self.analysis = dict(mu_khz=cutoffs.tolist(), bootstrap_samples=0,
                             estimator="Saved calibrated C_metric times finite-window kernel",
                             uncertainty="Central estimates; new-cutoff errors not recomputed",
                             background_start_us=background_start_us,
                             background_model="Late aggregate A exp(-rate*t), extrapolated across the window",
                             background_uncertainty="Not propagated into background-subtracted metrics",
                             background_fit_failure="Use original component; fit-valid flag remains false",
                             theory=theory, kerr_mhz=None if kerr is None else float(kerr))
        return data

    def _add_metric_prediction(self, couplings_mhz, kerr_mhz, cutoffs_khz, correlations=True):
        data = self.data
        prediction_directions = self.directions.copy()
        if "agp_metric_representative_storage" in data:
            prediction_directions += [storage for storage in self.swap_stors
                                      if storage not in self.directions]
        prediction = ensemble_metric_prediction(
            self.photon_sector_number, data["disorder_detunings_mhz"], couplings_mhz,
            kerr_mhz, prediction_directions, self.swap_stors, data["disorder_patterns"],
            data["time_us"] if correlations else [0., float(data["time_us"][-1])], cutoffs_khz)
        local_axis_count = len(self.directions)
        for key in ("C1_theory", "agp_theory", "agp_theory_window"):
            prediction[key] = prediction[key][:local_axis_count]
        for key in ("C_metric_local_theory", "agp_metric_local_theory",
                    "agp_metric_local_theory_window"):
            prediction[key] = prediction[key][..., :local_axis_count, :local_axis_count]
        if not correlations:
            prediction = {name: value for name, value in prediction.items() if not name.startswith("C")}
        data.update(prediction)
        data["agp_metric_theory_eigenvalues"], data["agp_metric_theory_eigenvectors"] = _eigensystem(
            data["agp_metric_theory"])
        if not correlations:
            return
        kernel = np.asarray([
            agp_kernel_weights(data["time_us"], cutoff / 1000) for cutoff in cutoffs_khz])
        for suffix in ("", "_local"):
            data[f"agp_metric{suffix}_theory_sampled_window"] = _integrate_correlations(
                kernel, data[f"C_metric{suffix}_theory"])
        data["agp_theory_sampled_window"] = (1000 * float(data["coupling_mhz"]))**2 * np.diagonal(
            data["agp_metric_local_theory_sampled_window"], axis1=-2, axis2=-1).T

    def manifest_parameters(self):
        parameters = super().manifest_parameters()
        parameters.update(ro_stors=self.ro_stors, disorder_patterns=self.disorder_patterns,
                          calibration=self.readout_calibration)
        return parameters

    def display(self, raw=False):
        """C_1 of each direction (the sequential display of ``main``; ``agp_ensemble_display``)."""
        with plot_style.context():
            return sequential_population_display(self, raw=raw)

    @classmethod
    def _from_manifest_kwargs(cls, manifest, path):
        parameters = manifest["parameters"]
        return {key: parameters[key] for key in (
            "direction", "disorder_khz", "ro_stors", "disorder_patterns")}


class CentralBosonAGPSequentialEnsembleDisorderScan(CentralBosonAGPEnsembleDisorderScan):
    """One ensemble parent per scan, with explicit sequential plot delegation.

    The sequential plotting methods are reused without inheriting their Scan
    class to avoid diamond inheritance through CentralBosonAGPDisorderScan.
    """

    child_class = CentralBosonAGPSequentialEnsembleExperiment
    SHARED = ("photon_sector_number", "directions", "ro_stor", "swap_stors", "cycles",
              "ro_stors", "disorder_patterns")

    @classmethod
    def from_patterns(cls, disorder_khz, patterns, photon_sector_number, direction,
                      swap_stors, cycles, calibration=None, disorder_seed=None, notes="",
                      ro_stors=None):
        patterns = np.asarray(patterns, dtype=float)
        parts = [cls.child_class(
            photon_sector_number, direction, swap_stors, cycles,
            strength * patterns / 1000, calibration=calibration, disorder_khz=strength,
            disorder_seed=disorder_seed, notes=notes, ro_stors=ro_stors,
            disorder_patterns=patterns) for strength in disorder_khz]
        return cls(parts, notes=notes)

    # Stage settings of ``analyze_stages`` (docs/qsim/dataset_stages.md). ``background_start_us``
    # None: no background stage. The cutoff grid of the AGP(mu) curves, in kHz.
    STAGE_DEFAULTS = dict(background_start_us=None, window="hann", theory=True,
                          mu_grid_khz=np.geomspace(0.5, 500, 37).tolist())
    POPULATION_STACK_KEYS = ("n_mean", "n_mean_corrected", "n_err")
    DRAW_KEYS = ("C1_samples", "C_metric_samples")

    def _stack_parts(self):
        data = super()._stack_parts()
        first = self.children[0].data
        for key in ("directions", "ro_stors", "disorder_patterns", "agp_metric_axes",
                    "agp_metric_local_axes", "agp_metric_units", "agp_metric_available",
                    "occupations"):
            data[key] = first[key].copy()
        for key in (*self.POPULATION_STACK_KEYS, "couplings_mhz", "recorded_kerr_mhz",
                    "theory_kerr_mhz"):
            if all(key in part.data for part in self.children):
                data[key] = np.stack([part.data[key] for part in self.children])
        for key in self.DRAW_KEYS:
            # The number of valid draws can differ between W: pad with NaN. float32 halves
            # the file; the draws only set errors.
            if all(key in part.data for part in self.children):
                draws = [np.asarray(part.data[key], dtype=np.float32) for part in self.children]
                padded = np.full((len(draws), max(len(d) for d in draws), *draws[0].shape[1:]),
                                 np.nan, dtype=np.float32)
                for row, values in enumerate(draws):
                    padded[row, :len(values)] = values
                data[key] = padded
        for key in first:
            if key.startswith(("agp_metric", "C_metric")) and key not in data:
                data[key] = np.stack([part.data[key] for part in self.children])
        for key in ("coupling_mhz", "herald_acceptance"):
            data[key] = np.stack([part.data[key] for part in self.children])
        data["agp_list"] = data["agp"]
        data["agp_metric_list"] = data["agp_metric"]
        return self.analyze_stages(**getattr(self, "stage_settings", {}))

    def analyze(self, mu=None, bootstrap_samples=300, seed=0, theory=True, kerr_mhz=None,
                **stage_settings):
        """Every stage, raw to AGP. -> data.

        With parts (jobs, or W files with their labels): each W is analyzed (``mu``,
        ``bootstrap_samples``, ``seed``, ``theory``, ``kerr_mhz``), then stacked, then
        ``analyze_stages(**stage_settings)``. From a scan file alone (no parts): only
        ``analyze_stages``, from the saved correlations and their draws; ``mu`` then sets the
        cutoffs of the AGP against W. Settings not given keep the saved ones.
        """
        analysis = getattr(self, "analysis", None) or getattr(self, "attrs", {}).get("analysis") or {}
        saved = {key: value for key, value in analysis.get("stages", {}).items()
                 if key in self.STAGE_DEFAULTS}
        self.stage_settings = {**self.STAGE_DEFAULTS, **saved, **stage_settings}
        self.stage_settings["theory"] = theory
        if self.children:
            for part in self.children:
                part.analyze(mu=mu, bootstrap_samples=bootstrap_samples, seed=seed, theory=theory,
                             kerr_mhz=kerr_mhz)
            return self._stack_parts()
        if not self.data:
            raise ValueError("no parts and no saved data")
        if mu is not None:
            self.data["agp_mu"] = np.atleast_1d(np.asarray(mu, dtype=float))
        return self.analyze_stages(**self.stage_settings)

    def stage_figures(self):
        """-> [(name, caption, figure)] of the stages in the file; [] if it has none."""
        from experiments.qsim.agp_stage_figures import stage_figures
        self.analysis = getattr(self, "analysis", None) or getattr(self, "attrs", {}).get("analysis", {})
        return stage_figures(self) if self.analysis.get("stages") else []

    def stage_provenance(self):
        """-> one Markdown line on the stage settings, for the vault note."""
        stages = (getattr(self, "analysis", None) or self.attrs.get("analysis", {}))["stages"]
        draws = stages.get("bootstrap_draws") or []
        return (f"Settings: background from {stages.get('background_start_us')} us, "
                f"{stages.get('window')} window, cutoffs {stages.get('mu_khz')} kHz, "
                f"{min(draws) if draws else 0} to {max(draws) if draws else 0} bootstrap draws per W.")

    def analyze_stages(self, background_start_us=None, window="hann", theory=True,
                       mu_grid_khz=None):
        """Stages 1-6 of docs/qsim/dataset_stages.md from the stacked arrays. -> data.

        Reads only ``data``: the correlations ``C1_corrected`` (``C1`` without a calibration) and
        ``C_metric``, their bootstrap draws (``C1_samples``, ``C_metric_samples``) and the
        recorded values. So it runs on a scan loaded from its file. Every error comes from the
        draws. Adds (W first; d = direction, t = time, f = frequency, mu = ``agp_mu``, g = the
        cutoff grid ``mu_grid_khz``):

        - 1 populations: ``n_theory`` (W, state, t, mode), closed system, beside the measured
          ``n_mean``, ``n_mean_corrected``, ``n_err``.
        - 3 background (when ``background_start_us`` is set): the fit A exp(-rate t), t >= start,
          of each C1 and metric component, and of each draw. ``C1_bg_amplitude``,
          ``C1_bg_rate_per_us`` (+ ``_err``), ``C1_bg_valid``, ``C1_bg_valid_fraction`` (W, d);
          ``C1_background``, ``C1_connected``, ``C1_connected_err`` (W, d, t); the same with
          ``C_metric_`` (W, t, 2, 2 for traces). Theory: ``C1_theory_dc`` (W, d),
          ``C_metric_theory_dc`` (W, 2, 2), the infinite-time averages, and
          ``C1_theory_connected``, ``C_metric_theory_connected``.
        - 4 spectrum: ``spectrum_f_khz``; ``S_C1`` (W, d, f) and ``S_C1_err``, ``S_C1_connected``
          (+ ``_err``), ``S_C1_theory``, ``S_C1_theory_connected``.
        - 5 AGP(mu) curves on ``mu_grid_khz``: ``agp_curve`` (W, d, g) (+ ``_err``),
          ``agp_curve_connected`` (+ ``_err``); theory ``agp_curve_theory`` (infinite time),
          ``agp_curve_theory_sampled`` and ``agp_curve_theory_sampled_connected`` (the same
          kernel on the same time grid as the measurement).
        - 6 against W at ``agp_mu``: ``agp``, ``agp_err``, ``agp_metric``, ``agp_metric_err``
          (+ ``_scaled``) again from the correlations, ``agp_connected``, ``agp_metric_connected``
          (+ ``_err``, ``_scaled``); theory ``agp_theory``, ``agp_theory_window`` (analytic
          window), ``agp_metric_theory``, ``agp_metric_theory_window``.
        """
        from fitting.qsim.agp_stages import (background_stage, draw_error, kernel_stage,
                                             spectrum_stage)
        data = self.data
        times = np.asarray(data["time_us"], dtype=float)
        grid = np.asarray(self.STAGE_DEFAULTS["mu_grid_khz"] if mu_grid_khz is None else mu_grid_khz,
                          dtype=float)
        cutoffs = np.atleast_1d(np.asarray(data["agp_mu"], dtype=float))
        strengths = np.asarray(data["disorder_khz"], dtype=float)
        coupling = np.asarray(data["coupling_mhz"], dtype=float).reshape(-1)
        coupling = np.broadcast_to(coupling, strengths.shape)
        metric_scale = (2 * np.pi / 1000)**2
        agp_scale = (2 * np.pi * coupling)**2  # (2 pi / 1000)^2 (1000 g)^2, per W
        local_key = "C1_corrected" if "C1_corrected" in data else "C1"
        local = np.asarray(data[local_key], dtype=float)
        local_draws = data.get("C1_samples")
        metric = np.moveaxis(np.asarray(data["C_metric"], dtype=float), 1, -1)  # (W, 2, 2, t)
        metric_draws = data.get("C_metric_samples")
        if metric_draws is not None:
            metric_draws = np.moveaxis(np.asarray(metric_draws, dtype=float), 2, -1)
        if local_draws is not None:
            local_draws = np.asarray(local_draws, dtype=float)

        def draws(array, row):
            return None if array is None else array[row]

        def per_w(function):
            return [function(row) for row in range(len(strengths))]

        # 6 (and the inputs of 3-5): the kernel integrals of the measured correlations.
        out = {}
        for row_values in per_w(lambda row: (
                kernel_stage(times, local[row], draws(local_draws, row), cutoffs, agp_scale[row]),
                kernel_stage(times, metric[row], draws(metric_draws, row), cutoffs, metric_scale))):
            for name, (values, errors) in zip(("agp", "agp_metric"), row_values):
                out.setdefault(name, []).append(values)
                out.setdefault(f"{name}_err", []).append(errors)
        data["agp"], data["agp_err"] = np.stack(out["agp"]), np.stack(out["agp_err"])
        data["agp_metric"] = np.moveaxis(np.stack(out["agp_metric"]), -1, 1)  # (W, mu, 2, 2)
        data["agp_metric_err"] = np.moveaxis(np.stack(out["agp_metric_err"]), -1, 1)
        squared = (1000 * coupling)[:, None, None, None]**2
        data["agp_metric_scaled"] = data["agp_metric"] * squared
        data["agp_metric_scaled_err"] = data["agp_metric_err"] * squared
        data["agp_list"], data["agp_metric_list"] = data["agp"], data["agp_metric"]

        # 5: AGP(mu) curves of the measured C1.
        curves = per_w(lambda row: kernel_stage(times, local[row], draws(local_draws, row), grid,
                                                agp_scale[row]))
        data["mu_grid_khz"] = grid
        data["agp_curve"] = np.stack([values for values, _ in curves])
        data["agp_curve_err"] = np.stack([errors for _, errors in curves])

        # 4: spectra of the measured C1.
        frequencies = spectrum_frequencies_khz(times)
        spectra = per_w(lambda row: spectrum_stage(times, local[row], draws(local_draws, row),
                                                   frequencies, window))
        data["spectrum_f_khz"] = frequencies
        data["S_C1"] = np.stack([values for values, _ in spectra])
        data["S_C1_err"] = np.stack([errors for _, errors in spectra])

        # 3: the background, measured; then 4-6 of the connected part.
        if background_start_us is not None:
            local_error = (np.asarray(data["C1_err"], dtype=float) if local_draws is None
                           else draw_error(np.moveaxis(local_draws, 1, 0)))
            metric_error = (None if metric_draws is None
                            else draw_error(np.moveaxis(metric_draws, 1, 0)))
            fits = {"C1": per_w(lambda row: background_stage(
                        times, local[row], draws(local_draws, row), background_start_us,
                        local_error[row])),
                    "C_metric": per_w(lambda row: background_stage(
                        times, metric[row], draws(metric_draws, row), background_start_us,
                        None if metric_error is None else metric_error[row]))}
            for prefix, results in fits.items():
                stack = {key: np.stack([result[key] for result in results])
                         for key in ("amplitude", "amplitude_err", "rate_per_us", "rate_per_us_err",
                                     "valid", "valid_fraction", "background", "connected",
                                     "connected_err")}
                if prefix == "C_metric":  # traces back to (W, t, 2, 2)
                    for key in ("background", "connected", "connected_err"):
                        stack[key] = np.moveaxis(stack[key], -1, 1)
                for key in ("amplitude", "amplitude_err", "rate_per_us", "rate_per_us_err",
                            "valid", "valid_fraction"):
                    data[f"{prefix}_bg_{key}"] = stack[key]
                data[f"{prefix}_background"] = stack["background"]
                data[f"{prefix}_connected"] = stack["connected"]
                data[f"{prefix}_connected_err"] = stack["connected_err"]
            data["bg_start_us"] = np.asarray(float(background_start_us))
            local_connected = [result["connected"] for result in fits["C1"]]
            local_connected_draws = [result["connected_draws"] for result in fits["C1"]]
            metric_connected = [result["connected"] for result in fits["C_metric"]]
            metric_connected_draws = [result["connected_draws"] for result in fits["C_metric"]]
            agp = per_w(lambda row: kernel_stage(times, local_connected[row],
                                                 local_connected_draws[row], cutoffs, agp_scale[row]))
            data["agp_connected"] = np.stack([values for values, _ in agp])
            data["agp_connected_err"] = np.stack([errors for _, errors in agp])
            agp_metric = per_w(lambda row: kernel_stage(times, metric_connected[row],
                                                        metric_connected_draws[row], cutoffs,
                                                        metric_scale))
            data["agp_metric_connected"] = np.moveaxis(np.stack([v for v, _ in agp_metric]), -1, 1)
            data["agp_metric_connected_err"] = np.moveaxis(np.stack([e for _, e in agp_metric]), -1, 1)
            data["agp_metric_connected_scaled"] = data["agp_metric_connected"] * squared
            data["agp_metric_connected_scaled_err"] = data["agp_metric_connected_err"] * squared
            curves = per_w(lambda row: kernel_stage(times, local_connected[row],
                                                    local_connected_draws[row], grid, agp_scale[row]))
            data["agp_curve_connected"] = np.stack([values for values, _ in curves])
            data["agp_curve_connected_err"] = np.stack([errors for _, errors in curves])
            spectra = per_w(lambda row: spectrum_stage(times, local_connected[row],
                                                       local_connected_draws[row], frequencies, window))
            data["S_C1_connected"] = np.stack([values for values, _ in spectra])
            data["S_C1_connected_err"] = np.stack([errors for _, errors in spectra])

        if theory and ("theory_kerr_mhz" in data or "recorded_kerr_mhz" in data) \
                and "disorder_detunings_mhz" in data:
            self._stage_theory(background_start_us is not None, grid, cutoffs, frequencies, window)

        analysis = dict(getattr(self, "analysis", None)
                        or getattr(self, "attrs", {}).get("analysis") or {})
        analysis["stages"] = dict(
            background_start_us=background_start_us, window=window, theory=theory,
            mu_grid_khz=grid.tolist(), mu_khz=cutoffs.tolist(), correlation_key=local_key,
            bootstrap_draws=[int(np.isfinite(d.reshape(len(d), -1)).any(axis=1).sum())
                             for d in (local_draws if local_draws is not None else [])],
            uncertainty="Standard deviation over the bootstrap draws of the correlations; the "
                        "background is fitted again on each draw",
            background_model="A exp(-rate t) fitted for t >= background_start_us (weighted by the "
                             "draw error); NaN where the fit has no finite decay",
            theory_dc="Infinite-time average of the closed-system correlator, averaged over the "
                      "realizations (ensemble_metric_dc)",
            spec="docs/qsim/dataset_stages.md")
        self.analysis = analysis
        return data

    def _stage_theory(self, connected, grid, cutoffs, frequencies, window):
        """The closed-system side of ``analyze_stages``, W by W (theory/qsim/agp_ensemble.py)."""
        from fitting.qsim.agp_stages import kernel_stage, spectrum_stage
        from theory.qsim.agp_ensemble import ensemble_metric_dc, ensemble_populations
        data = self.data
        times = np.asarray(data["time_us"], dtype=float)
        photons = int(data["photon_sector_number"])
        directions = np.asarray(data["directions"]).astype(int).tolist()
        swap_stors = np.asarray(data["swap_stors"]).astype(int).tolist()
        patterns = np.asarray(data["disorder_patterns"], dtype=float)
        if "agp_metric_representative_storage" in data:
            missing = [storage for storage in swap_stors if storage not in directions]
        else:
            missing = []
        all_cutoffs = np.concatenate([cutoffs, grid])
        rows = {}
        for row in range(len(data["disorder_khz"])):
            detunings = np.asarray(data["disorder_detunings_mhz"][row], dtype=float)
            couplings = np.asarray(data["couplings_mhz"][row], dtype=float)
            # The Kerr of the W analysis (theory_kerr_mhz; it can be set by hand), else recorded.
            kerrs = np.asarray(data.get("theory_kerr_mhz", data.get("recorded_kerr_mhz")),
                               dtype=float).reshape(-1)
            kerr = float(kerrs[row if kerrs.size > 1 else 0])
            prediction = ensemble_metric_prediction(
                photons, detunings, couplings, kerr, directions + missing, swap_stors, patterns,
                [0., float(times[-1])], all_cutoffs)
            count = len(directions)
            values = {
                "agp_theory": prediction["agp_theory"][:count, :len(cutoffs)],
                "agp_theory_window": prediction["agp_theory_window"][:count, :len(cutoffs)],
                "agp_metric_theory": prediction["agp_metric_theory"][:len(cutoffs)],
                "agp_metric_theory_window": prediction["agp_metric_theory_window"][:len(cutoffs)],
                "agp_curve_theory": prediction["agp_theory"][:count, len(cutoffs):],
            }
            if "occupations" in data and "ro_stors" in data:
                values["n_theory"] = ensemble_populations(
                    photons, detunings, couplings, kerr, swap_stors, np.asarray(data["occupations"]),
                    np.asarray(data["ro_stors"]).astype(int).tolist(), times)
            if "C1_theory" in data:
                scale = (2 * np.pi * float(np.mean(np.abs(couplings))))**2
                c1 = np.asarray(data["C1_theory"][row], dtype=float)
                values["agp_curve_theory_sampled"] = kernel_stage(times, c1, None, grid, scale)[0]
                values["S_C1_theory"] = spectrum_stage(times, c1, None, frequencies, window)[0]
                if connected:
                    dc = ensemble_metric_dc(photons, detunings, couplings, kerr, directions + missing,
                                            swap_stors, patterns)
                    values["C1_theory_dc"] = np.diagonal(dc["local"])[:count]
                    values["C_metric_theory_dc"] = dc["target"]
                    c1_connected = c1 - values["C1_theory_dc"][:, None]
                    values["C1_theory_connected"] = c1_connected
                    values["agp_curve_theory_sampled_connected"] = kernel_stage(
                        times, c1_connected, None, grid, scale)[0]
                    values["S_C1_theory_connected"] = spectrum_stage(
                        times, c1_connected, None, frequencies, window)[0]
                    if "C_metric_theory" in data:
                        values["C_metric_theory_connected"] = (
                            np.asarray(data["C_metric_theory"][row]) - dc["target"][None])
            for key, value in values.items():
                rows.setdefault(key, []).append(value)
        for key, value in rows.items():
            data[key] = np.stack(value)

    def display(self, mu=None, theory=True):
        """AGP against W per direction and cutoff (the sequential display of ``main``)."""
        with plt.style.context(["default", {"font.size": 14}]):
            return sequential_agp_display(self, mu=mu, theory=theory)

    def subtract_dc(self, start_us, raw=False, theory=True):
        """Remove the DC part of every C1(W, direction): measured and closed system. -> data.

        Measured: the fit A exp(-rate t) for t >= ``start_us`` (``subtract_background``,
        weighted by ``C1_err``) is the DC part damped by loss; ``C1_connected`` is C1 minus it
        (``C1_corrected`` unless ``raw``). Also ``C1_background_amplitude``,
        ``C1_background_rate_per_us`` and ``C1_background_start_us``. A fit that fails, or
        gives no finite decay, leaves NaN in ``C1_connected``. Closed system (with
        ``C1_theory``): ``C1_theory_dc``, the infinite-time average (``ensemble_dc``, at the
        recorded couplings and Kerr of each W), and ``C1_theory_connected`` = C1_theory minus
        it. Works on the saved arrays; no jobs.
        """
        data = self.data
        key = "C1" if raw or "C1_corrected" not in data else "C1_corrected"
        times = np.asarray(data["time_us"])
        measured = np.asarray(data[key], dtype=float)
        connected = np.full(measured.shape, np.nan)
        amplitude, rate = np.full(measured.shape[:2], np.nan), np.full(measured.shape[:2], np.nan)
        for index in np.ndindex(*measured.shape[:2]):
            label = f"W = {float(data['disorder_khz'][index[0]]):g} kHz, direction {data['directions'][index[1]]}"
            try:
                trace, fit = subtract_background(times, measured[index], data["C1_err"][index], start_us)
            except (RuntimeError, ValueError) as error:
                warnings.warn(f"{label}: background fit failed: {error}", stacklevel=2)
                continue
            if not (np.isfinite([fit["amplitude"], fit["rate_per_us"]]).all() and fit["rate_per_us"] > 0):
                warnings.warn(f"{label}: background fit is not a finite decay", stacklevel=2)
                continue
            connected[index], amplitude[index], rate[index] = trace, fit["amplitude"], fit["rate_per_us"]
        data.update(C1_connected=connected, C1_background_amplitude=amplitude,
                    C1_background_rate_per_us=rate, C1_background_start_us=np.asarray(float(start_us)))
        if theory and "C1_theory" in data:
            dc = np.array([ensemble_dc(int(data["photon_sector_number"]), data["disorder_detunings_mhz"][row],
                                       data["couplings_mhz"][row], float(data["recorded_kerr_mhz"][row]),
                                       data["directions"], data["swap_stors"])
                           for row in range(len(data["disorder_khz"]))])
            data.update(C1_theory_dc=dc, C1_theory_connected=np.asarray(data["C1_theory"]) - dc[..., None])
        return data

    def display_correlation(self, raw=False):
        """C_1 per W and direction (the sequential ``display_traces`` of ``main``)."""
        return sequential_traces_display(self, raw=raw)

    def display_spectrum(self, mu=None, directions=None, window="hann", max_khz=None,
                         raw=False, theory=True, log=False, connected=False):
        """Transform saved C1(W, direction, time), without raw JOBs or reanalysis.

        ``connected``: the spectra of C1 with its DC part removed (``subtract_dc`` first):
        the measured fit A exp(-rate t) and the theory's infinite-time average.
        ``log``: |S(f)| on log-log axes, f > 0 only, with a dotted line at 2/T.
        This shows the spectrum over all decades: the 1/f^2 tail of a slowly
        decaying DC part, the features above it, and the shot-noise floor.

        Rows are W and columns are local probe directions (0 denotes Kerr).
        Theory uses its saved correlator with the identical window and grid.
        Filters have unit peak; spectra retain their measured normalization and
        DC contribution. No background subtraction or decay correction is made.
        No uncertainty band is inferred from pointwise C1_err: the saved file
        does not contain the time covariance required for spectral uncertainty.
        """
        data = self.data
        window = window or "hann"
        available_directions = data["directions"].tolist()
        selected_directions = np.atleast_1d(
            available_directions if directions is None else directions).astype(int)
        direction_indices = [available_directions.index(direction) for direction in selected_directions]
        times = data["time_us"]
        frequencies = spectrum_frequencies_khz(times)
        frequency_limit = frequencies[-1] if max_khz is None else min(max_khz, frequencies[-1])
        frequencies = frequencies[(frequencies <= frequency_limit) & ((frequencies > 0) | (not log))]
        transform = cosine_transform_weights(times, frequencies / 1000, window) / 1000
        key = "C1" if raw or "C1_corrected" not in data else "C1_corrected"
        theory_key = "C1_theory"
        if connected:
            if "C1_connected" not in data:
                raise ValueError("run subtract_dc(start_us) first")
            key, theory_key = "C1_connected", "C1_theory_connected"
        measured_spectra = data[key][:, direction_indices, :] @ transform.T
        theory_spectra = (data[theory_key][:, direction_indices, :] @ transform.T
                          if theory and theory_key in data else None)
        cutoffs = self.shown_cutoffs(mu)
        with plt.style.context("default"):
            figure, axes = plt.subplots(
                len(data["disorder_khz"]), len(selected_directions), squeeze=False, sharex=True,
                figsize=(9 * len(selected_directions), 2 * len(data["disorder_khz"])),
                constrained_layout=True)
            for row, strength in enumerate(data["disorder_khz"]):
                for column, direction in enumerate(selected_directions):
                    axis = axes[row, column]
                    shown = np.abs if log else (lambda values: values)
                    axis.plot(frequencies, shown(measured_spectra[row, column]), lw=1, label="measured")
                    if theory_spectra is not None:
                        axis.plot(frequencies, shown(theory_spectra[row, column]), "k--", lw=1,
                                  label="closed system, same window")
                    if log:
                        axis.set(xscale="log", yscale="log")
                        axis.axvline(2000 / times[-1], color="gray", ls=":", lw=1, label="2/T")
                    probe_name = "Kerr" if direction == 0 else f"Storage {direction}"
                    axis.set_xlim(frequencies[0] if log else 0, frequency_limit)
                    axis.set_ylabel(f"W = {strength:g} kHz\n{'|S|' if log else 'S'} (1/kHz)", fontsize=8)
                    if row == 0 and len(selected_directions) > 1:
                        axis.set_title(probe_name, fontsize=10)
                    if row == len(axes) - 1:
                        axis.set_xlabel("f (kHz)")
                    if len(cutoffs):
                        filter_axis = axis.twinx()
                        for cutoff in cutoffs:
                            shape = 4 * cutoff**2 * frequencies**2 / (frequencies**2 + cutoff**2)**2
                            filter_axis.plot(frequencies, shape, ":", lw=1,
                                             label=rf"filter, $\mu={cutoff:g}$ kHz")
                        low, high = axis.get_ylim()
                        filter_axis.set(
                            ylim=(0, 1.05) if log else (1.05 * min(low, 0) / max(high, 1e-12), 1.05),
                            yticks=[])
                    if row == column == 0:
                        handles, labels = axis.get_legend_handles_labels()
                        if len(cutoffs):
                            other_handles, other_labels = filter_axis.get_legend_handles_labels()
                            handles, labels = handles + other_handles, labels + other_labels
                        axis.legend(handles, labels, fontsize=7, ncol=2)
            kind = ("DC removed" if connected else "raw" if key == "C1" else "confusion corrected")
            probe = ("Kerr" if selected_directions[0] == 0 else f"Storage {selected_directions[0]}")
            title = f"{probe} C1" if len(selected_directions) == 1 else "C1"
            figure.suptitle(f"{title} spectrum, {kind}, {window} window; "
                           f"1/T = {1000 / times[-1]:.2g} kHz", fontsize=10)
        return figure, axes

    def display_metric(self, mu=None, theory=True):
        """Show KK, KW and WW side by side in the original AGP scan style.

        Axes retain their (component, cutoff) indexing; every cutoff gets a row.
        """
        data = self.data
        cutoffs = data["agp_mu"]
        columns = range(len(cutoffs)) if mu is None else [int(np.argmin(abs(cutoffs - mu)))]
        entries = [(0, 0, "KK"), (0, 1, "KW"), (1, 1, "WW")]
        scale = (1000 * data["coupling_mhz"])**2
        with plt.style.context(["default", {"font.size": 14}]):
            figure, panels = plt.subplots(len(columns), 3, squeeze=False,
                                          figsize=(12, 3.6 * len(columns)), constrained_layout=True)
            axes = panels.T
            for row, (first, second, label) in enumerate(entries):
                for column, cutoff in enumerate(columns):
                    axis = axes[row, column]
                    axis.errorbar(data["disorder_khz"],
                                  data["agp_metric_scaled"][:, cutoff, first, second],
                                  data["agp_metric_scaled_err"][:, cutoff, first, second],
                                  fmt="o-", ms=4, capsize=2, label="measured")
                    if "agp_metric_background_subtracted_scaled" in data and np.any(
                            data["C_metric_background_enabled"]):
                        axis.plot(data["disorder_khz"], data["agp_metric_background_subtracted_scaled"][
                            :, cutoff, first, second], "s-", ms=4, label="background subtracted")
                    if theory and "agp_metric_theory" in data:
                        axis.plot(data["disorder_khz"], scale * data[
                            "agp_metric_theory_window"][:, cutoff, first, second],
                            "x:", color="gray", label="closed system, same window")
                        axis.plot(data["disorder_khz"], scale * data[
                            "agp_metric_theory"][:, cutoff, first, second],
                            "k--", lw=1, label="closed system, infinite time")
                    axis.set(xlabel="Disorder RMS (kHz)", ylabel=rf"$g_{{ref}}^2 g_{{{label}}}$",
                             title=rf"$\mu = {cutoffs[cutoff]:g}$ kHz")
                    axis.legend(fontsize=7)
        return figure, axes
