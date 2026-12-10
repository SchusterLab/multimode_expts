"""Central-boson AGP data in three layers, each file pointing to the layer below.

- ``FockPopulationExperiment`` (``fock_population.py``): one job, one prepared
  state |i>, one read mode r, a cycle sweep. Shots, and raw and corrected
  ``<i|n_r(t)|i>`` and ``<i|n_r^2(t)|i>``.
- ``CentralBosonAGPExperiment``: the jobs of one disorder strength W, one per
  |i> with the direction mode d occupied. Adds the sector-averaged two-time
  correlations C_1(t) and C_2(t), the AGP kernel integral of C_1 and the
  closed-system theory of both. No shots.
- ``CentralBosonAGPDisorderScan``: one ``CentralBosonAGPExperiment`` per W.
  Only the C_k(W, t) maps, the AGP (W, mu) maps and their axes.

Each assembled layer writes a manifest YAML (the files of the layer below) and
a small HDF5 (``AssembledExperiment.save``). ``from_manifest`` re-assembles from
the layer below. The scan HDF5 also holds what ``analyze()`` and the theory read
from the jobs (``ANALYSIS_INPUTS``: the stacked populations, the recorded
couplings, Kerr and calibration shots), so ``from_h5file`` gives a scan that
analyzes without opening the job files (``load_scan`` does this). Scan files saved
before 2026-11-10 have only the arrays; ``rewrite_h5`` saves them again.

analyze(mu=...) takes cutoffs in kHz (one or many; default g L/D). The AGP is
the kernel integral of the measured C_1 over its window (``fitting.qsim.agp``),
with shot and readout-calibration errors, and optionally with a local T1
compensation; no fit. The theory (``theory.qsim``) is the closed system at the
recorded couplings, detunings and Kerr: C_1(t), the AGP of the same window, and
the infinite-time AGP. It is for comparison only and never changes a measured value.
"""
from datetime import datetime
from itertools import product
from math import comb
import json
import shutil
from pathlib import Path
import warnings

import h5py
import matplotlib.pyplot as plt
import numpy as np
from slab import AttrDict

import yaml

from experiments.assembled_data import (
    ASSEMBLED_DIR,
    AssembledExperiment,
    code_version,
    decoded_attrs,
    experiment_root,
    named_stem,
    read_assembled_h5,
    read_manifest,
    write_assembled_h5,
)
from experiments import vault_datasets
from experiments.data_paths import JOB_ID_RE, DataPathError, locate
from experiments.qsim.agp_display import (
    AGP_LABEL,
    AGPDisplayMixin,
    MissingStageData,
    _grid_figure,
    _small_text,
)
from experiments.qsim.fock_population import (
    FockPopulationExperiment,
    FockPopulationSetExperiment,
    assembled_from_h5file,
    mode_name,
    multiparity_moment_error,
)
from fitting.qsim.agp import (
    agp_kernel_weights,
    calibration_error_factors,
    spectral_function,
    spectrum_frequencies_khz,
    subtract_background,
)
from theory.qsim.agp import (
    probe_values,
    spectral_agp,
    spectral_weights,
    split_dc,
    two_time_correlation,
)
from theory.qsim.central_boson import fixed_n_hamiltonian

# The photon numbers multiparity readout resolves (n mod 4, n <= 3).
NUMBERS = np.arange(4.)[:, None]


def direction_sector(photon_sector_number, swap_stors, direction):
    """-> fixed-N occupations contributing to the selected AGP direction.

    ``direction`` is 0 for M1 Kerr (n_M1 >= 2), else a storage ID (n_s >= 1).
    The states are in ascending lexicographic order.
    """
    modes = [0, *swap_stors]
    if direction not in modes:
        raise ValueError(f"direction {direction} is not M1 (0) or one of {list(swap_stors)}")
    index = modes.index(direction)
    minimum = 2 if direction == 0 else 1
    return [list(state) for state in product(range(photon_sector_number + 1), repeat=len(modes))
            if sum(state) == photon_sector_number and state[index] >= minimum]


def sector_dimension(photon_sector_number, mode_count):
    """-> the number of fixed-N Fock states of ``mode_count`` modes."""
    return comb(photon_sector_number + mode_count - 1, mode_count - 1)


def rms_khz(detunings):
    """-> the RMS of detunings given in MHz, in kHz (0 for no storages)."""
    detunings = np.asarray(detunings, dtype=float)
    return float(1e3 * np.sqrt(np.mean(detunings**2))) if detunings.size else 0.


def calibration_shots(calibration):
    """-> the shots per prepared state of a calibration record's file, or None.

    The recorded path is looked up in the data roots (``experiments.data_paths``).
    None when the record names no file, or the file is not found; the AGP errors
    are then shot-only.
    A heralded calibration (``HeraldedConfusionMatrixExperiment``) saves the kept
    shots of each row as ``multiparity_confusion_matrix_shot_counts``: one count per row.
    """
    fname = (calibration or {}).get("fname")
    if not fname:
        return None
    try:
        path = locate(fname)
    except DataPathError:
        return None
    if not path.is_file():
        return None
    with h5py.File(path, "r") as handle:
        if "multiparity_confusion_matrix_shot_counts" in handle:
            return np.asarray(handle["multiparity_confusion_matrix_shot_counts"][()], dtype=float)
        if "idata" not in handle or "config" not in handle.attrs:
            return None
        read_num = int(json.loads(handle.attrs["config"]).get("read_num", 0))
        shape = handle["idata"].shape
    if read_num < 1 or len(shape) != 2 or shape[1] % read_num:
        return None
    return shape[1] // read_num


class CentralBosonAGPExperiment(AGPDisplayMixin, FockPopulationSetExperiment):
    """The population jobs of one disorder strength, and their two-time correlations.

    One job per fixed-N state |i> with nonzero initial probe, all read in mode
    r = ``ro_stor`` (default d). Direction 0 probes P = n_M1(n_M1-1)/2;
    storage directions probe n_s. With O the selected probe and D the full sector,

        C_k(t) = Tr_N[O(t)^k O(0)^k] / D,

    for k = 1 (Kerr) or k = 1, 2 (storage). States with zero initial probe are
    not measured. The moments are photon-number moments only while n <= 3
    (multiparity reads n mod 4).

        agp = CentralBosonAGPExperiment(3, direction=7, swap_stors=[4, 5, 6, 7],
                                        cycles=range(0, 400, 4), detunings=detunings,
                                        calibration=calibration_h5)
        agp.acquire(runner)   # 15 short jobs; runner.ExptClass is FockPopulationExperiment
        agp.analyze(mu=[2, 5, 10], t1_us=635); agp.save("s7_w30")
        agp.display()         # every stage, raw to abstract (experiments.qsim.agp_display)

    ``data`` adds to the population set's arrays: ``C1``, ``C2`` (cycles,),
    ``C1_corrected``, ``C2_corrected`` with a correction, ``C1_err``, ``C2_err``
    (shot-only, of the corrected values when there are some),
    ``C1_calibration_factors`` (cycles, 4) when the calibration file is
    readable, ``disorder_khz``, ``direction``, ``photon_sector_number`` and
    ``sector_dimension``. With timing recorded and r = d, the spectrum of C_1
    on ``frequency_khz`` (0 to Nyquist by 1/(4T)): ``spectrum``, ``spectrum_err``
    and, background-subtracted, ``spectrum_with_background``. With couplings
    too, per cutoff in ``agp_mu`` (kHz, default ``DEFAULT_MU_KHZ``, the same
    for every W): ``agp`` and ``agp_err`` (dimensionless g^2 ||A_mu||^2),
    ``agp_t1`` and ``agp_t1_err`` with a T1, ``agp_connected`` with a
    background start, ``coupling_mhz`` and ``mu_gld_khz`` (g L/D). With a
    Kerr: ``C1_theory`` (cycles,), ``agp_theory`` (infinite time),
    ``agp_theory_window`` (the same kernel and window as the data),
    ``spectrum_theory`` and ``theory_kerr_mhz``. The HDF5 attribute
    ``analysis`` holds the settings.

    Without jobs, a W analyzes from ``frozen_inputs`` (``analysis_inputs()`` of
    the same W when its jobs were loaded; the scan HDF5 keeps them).
    """

    # The keys of ``data`` that hold the stacked populations (``_collect_populations``).
    POPULATION_KEYS = ("occupations", "ro_stor", "cycles", "swap_stors", "detunings", "time_us",
                       "shot_counts", "p_mod", "n_mean", "n2_mean", "n_err", "n2_err",
                       "p_mod_corrected", "n_mean_corrected", "n2_mean_corrected",
                       "confusion_matrix", "direction")
    # What analyze() reads from the jobs, without the jobs: populations and these.
    RECORDED_KEYS = ("recorded_couplings_mhz", "recorded_kerr_mhz", "calibration_shots")
    frozen_inputs = None

    def __init__(self, photon_sector_number, direction, swap_stors, cycles, detunings,
                 ro_stor=None, disorder_khz=None, calibration=None, notes=""):
        self.photon_sector_number = int(photon_sector_number)
        self.direction = int(direction)
        self.ro_stor = self.direction if ro_stor is None else int(ro_stor)
        occupations = direction_sector(self.photon_sector_number, list(swap_stors), self.direction)
        super().__init__([(occupation, self.ro_stor) for occupation in occupations], cycles,
                         swap_stors, detunings, calibration=calibration, notes=notes)
        # The label of the disorder strength; the detuning RMS when none is given.
        self.disorder_khz = rms_khz(self.detunings) if disorder_khz is None else float(disorder_khz)

    @classmethod
    def from_children(cls, children, job_ids=(), notes="", direction=None, disorder_khz=None):
        """Assemble loaded jobs of one W; they must be the whole direction sector.

        ``direction`` is required: the jobs do not record it.
        """
        if direction is None:
            raise ValueError("give the direction mode (0 for M1, else a storage ID)")
        entries, cycles, swap_stors, detunings, calibration = cls.shared_settings(children)
        modes = {mode for _, mode in entries}
        numbers = {sum(occupation) for occupation, _ in entries}
        if len(modes) != 1 or len(numbers) != 1:
            raise ValueError("the jobs must share one read mode and one photon number")
        agp = cls(numbers.pop(), direction, swap_stors, cycles, detunings, ro_stor=modes.pop(),
                  disorder_khz=disorder_khz, calibration=calibration, notes=notes)
        agp.children, agp.job_ids = agp._ordered(children, job_ids)
        agp._check_children()
        return agp

    @classmethod
    def _from_manifest_kwargs(cls, manifest, path):
        parameters = manifest["parameters"]
        return dict(direction=parameters["direction"], disorder_khz=parameters["disorder_khz"])

    @property
    def probes(self):
        """-> [(k, probe)] of the C_k of this direction (``theory.qsim.agp.probe_values``)."""
        return [(1, "kerr")] if self.direction == 0 else [(1, "number"), (2, "number_squared")]

    @property
    def mode_index(self):
        """-> the index of the direction mode in (M1, *swap_stors)."""
        return [0, *self.swap_stors].index(self.direction)

    def recorded_couplings_mhz(self):
        """-> the recorded M1-storage couplings of ``swap_stors`` (MHz), or None."""
        if not self.children:
            return self._frozen("recorded_couplings_mhz")
        params = self.children[0].recorded_derived_params() or {}
        if "couplings_MHz" not in params:
            return None
        couplings = np.asarray(params["couplings_MHz"], dtype=float)
        couplings = couplings[np.asarray(self.swap_stors, dtype=int) - 1]
        if not couplings.size or not np.all(np.isfinite(couplings)):
            raise ValueError("AGP requires finite recorded couplings")
        return couplings

    def recorded_kerr_mhz(self):
        """-> the M1 Kerr of the jobs' device config (MHz), or None."""
        if not self.children:
            kerr = self._frozen("recorded_kerr_mhz")
            return None if kerr is None else float(kerr)
        try:
            return float(np.asarray(self.children[0].cfg.device.manipulate.kerr).reshape(-1)[0])
        except (AttributeError, KeyError, IndexError, TypeError):
            return None

    def theory_spectrum(self, detunings=None, kerr_mhz=None, direction=None):
        """-> (differences_MHz, weights) of the C_1 probe, closed system.

        At the recorded couplings, ``detunings`` (MHz; default this W's) and
        ``kerr_mhz`` (default the recorded Kerr), for ``direction`` (default
        this experiment's). Needs the jobs.
        """
        direction = self.direction if direction is None else int(direction)
        couplings = self.recorded_couplings_mhz()
        kerr = self.recorded_kerr_mhz() if kerr_mhz is None else float(kerr_mhz)
        if couplings is None or kerr is None:
            raise ValueError("the theory needs recorded couplings and a Kerr (give kerr_mhz)")
        model = fixed_n_hamiltonian(self.photon_sector_number, 1 + len(self.swap_stors),
                                    self.detunings if detunings is None else detunings,
                                    couplings, kerr)
        values = probe_values(model.fock_basis, [0, *self.swap_stors].index(direction),
                              "kerr" if direction == 0 else "number")
        return spectral_weights(model, values)

    # The default cutoff axis (kHz), the same for every W: 41 log steps from 1 to 100, and 2, 5, 20, 50.
    DEFAULT_MU_KHZ = np.unique(np.round(np.concatenate([np.geomspace(1., 100., 41),
                                                        [2., 5., 20., 50.]]), 9))

    def analyze(self, mu=None, t1_us=None, t1_err_us=None, kerr_mhz=None,
                background_start_us=None, window="hann", **kwargs):
        """Build C_k, its spectrum S(f) and AGP(mu) curves, and the closed-system theory.

        First ``analyze_correlations`` (the jobs' populations and C_k), then
        per direction ``_direction_curves``. All processed curves of this W, on
        axes that do not depend on it: ``agp_mu`` (``mu`` in kHz, default
        ``DEFAULT_MU_KHZ``) and ``frequency_khz`` (0 to Nyquist by 1/(4T), from
        the time grid). g L/D is kept as ``mu_gld_khz``. S is the cosine
        transform of C_1 (``window``), background-subtracted when
        ``background_start_us`` is given, with ``spectrum_with_background`` and
        ``spectrum_theory``. ``t1_us``, ``t1_err_us``: T1 of the direction mode,
        for ``agp_t1``. ``kerr_mhz``: the Kerr of the theory (None: the recorded
        device Kerr). ``background_start_us``: also fit A e^{-rate t} to C_1 for
        t >= this time and integrate C_1 minus it (``agp_connected``, lab book
        Q5). The decaying DC part of C_1 is what the kernel picks up most at
        small mu; the closed-system theory has no such part in ``agp_theory``.
        ``agp_connected_err`` is shot and calibration noise only: not the error
        of the fitted background.
        """
        self.analyze_correlations(**kwargs)
        self.analysis = dict(mu_khz=None if mu is None else np.atleast_1d(mu).tolist(),
                             t1_us=t1_us, t1_err_us=t1_err_us, kerr_mhz=kerr_mhz,
                             background_start_us=background_start_us, window=window)
        for index, (direction, read_mode) in enumerate(self._read_directions()):
            correlations = {key: self._grid(key)[0, index] for key in
                            ("C1", "C1_corrected", "C1_err", "C1_calibration_factors")
                            if key in self.data}
            self._store(index, self._direction_curves(
                direction, read_mode, correlations, mu=mu, t1_us=t1_us, t1_err_us=t1_err_us,
                kerr_mhz=kerr_mhz, background_start_us=background_start_us, window=window))
        return self.data

    def analyze_correlations(self, **kwargs):
        """The first step of ``analyze``, with no settings: the jobs' populations and C_k(t).

        Enough for ``display_populations`` and ``display_correlations``. -> data.
        """
        if self.children or self.frozen_inputs is None:
            self._collect_populations(**kwargs)
        else:
            self.data = AttrDict({key: np.array(value) for key, value in self.frozen_inputs.items()
                                  if key in self.POPULATION_KEYS})
        corrected = "p_mod_corrected" in self.data
        shots = self._calibration_shots() if corrected else None
        if corrected and shots is None:
            warnings.warn("Calibration file not found: the AGP errors are shot-only.",
                          stacklevel=3)
        for index, (direction, read_mode) in enumerate(self._read_directions()):
            self._store(index, self._direction_correlations(
                direction, *self._correlation_inputs(read_mode), shots))
        self.data.update(disorder_khz=np.asarray(self.disorder_khz),
                         photon_sector_number=np.asarray(self.photon_sector_number),
                         sector_dimension=np.asarray(sector_dimension(
                             self.photon_sector_number, 1 + len(self.swap_stors))))
        return self.data

    def _frozen(self, key):
        """-> a recorded value of ``frozen_inputs``, None when absent or not finite."""
        if self.frozen_inputs is None:
            raise ValueError(f"{type(self).__name__} has no jobs and no saved inputs")
        value = self.frozen_inputs.get(key)
        if value is None or not np.all(np.isfinite(value)):
            return None
        return np.asarray(value, dtype=float)

    def _calibration_shots(self):
        if not self.children:
            shots = self._frozen("calibration_shots")
            return None if shots is None or shots < 1 else int(shots)
        return calibration_shots(self.calibration)

    def analysis_inputs(self):
        """-> what analyze() reads from the jobs: the populations in ``data`` and ``RECORDED_KEYS``.

        Missing recorded values are NaN, so the scan can stack them. Needs
        ``analyze_correlations()`` (or ``analyze()``) first.
        """
        if "p_mod" not in self.data:
            raise ValueError("run analyze_correlations() first")
        inputs = {key: np.asarray(value) for key, value in self.data.items()
                  if key in self.POPULATION_KEYS}
        couplings, kerr = self.recorded_couplings_mhz(), self.recorded_kerr_mhz()
        shots = self._calibration_shots() if "p_mod_corrected" in self.data else None
        inputs.update(
            recorded_couplings_mhz=np.full(len(self.swap_stors), np.nan) if couplings is None
            else np.asarray(couplings, dtype=float),
            recorded_kerr_mhz=np.asarray(np.nan if kerr is None else kerr),
            calibration_shots=np.asarray(np.nan if shots is None else shots))
        return inputs

    # -- the analysis steps; the sequential class changes only the first four --

    def _collect_populations(self, **kwargs):
        """Stack the jobs' populations into ``data`` (``FockPopulationSetExperiment.analyze``)."""
        FockPopulationSetExperiment.analyze(self, **kwargs)
        self.data["direction"] = np.asarray(self.direction)

    def _read_directions(self):
        """-> [(direction, read mode)] of the analyzed directions."""
        return [(self.direction, self.ro_stor)]

    def _correlation_inputs(self, read_mode):
        """-> (occupations, p_mod, p_mod_corrected or None, shot_counts, confusion or None)."""
        return (self.data["occupations"], self.data["p_mod"], self.data.get("p_mod_corrected"),
                self.data["shot_counts"], self.data.get("confusion_matrix"))

    def _store(self, index, result):
        """Put the curves of the ``index``-th direction into ``data``."""
        self.data.update(result)

    def _direction_correlations(self, direction, occupations, raw, corrected, counts, confusion,
                                shots):
        """-> C_k (and corrected, errors, calibration factors) of one direction.

        Over the prepared states with a nonzero initial probe; ``raw`` and
        ``corrected`` are (states, cycles, 4) multiparity probabilities.
        """
        dimension = sector_dimension(self.photon_sector_number, 1 + len(self.swap_stors))
        mode_index = [0, *self.swap_stors].index(direction)
        probes = [(1, "kerr")] if direction == 0 else [(1, "number"), (2, "number_squared")]
        rows = probe_values(np.asarray(occupations), mode_index, probes[0][1]) > 0
        occupations, raw, counts = np.asarray(occupations)[rows], np.asarray(raw)[rows], \
            np.asarray(counts)[rows]
        corrected = None if corrected is None else np.asarray(corrected)[rows]
        result = {}
        for k, probe in probes:
            weights = probe_values(occupations, mode_index, probe) / dimension
            values = probe_values(NUMBERS, 0, probe)
            result[f"C{k}"] = weights @ (raw @ values)
            if corrected is not None:
                result[f"C{k}_corrected"] = weights @ (corrected @ values)
            # The errors belong to the corrected values when there are some.
            row_errors = multiparity_moment_error(raw.reshape(-1, 4), counts.reshape(-1), values,
                                                  confusion)
            result[f"C{k}_err"] = np.sqrt(weights**2 @ row_errors.reshape(raw.shape[:2])**2)
            if k == 1 and shots is not None:
                factors = calibration_error_factors(corrected, confusion, shots, values)
                result["C1_calibration_factors"] = np.einsum("r,rta->ta", weights, factors)
        return result

    def _direction_curves(self, direction, read_mode, correlations, mu=None, t1_us=None,
                          t1_err_us=None, kerr_mhz=None, background_start_us=None,
                          window="hann"):
        """-> the spectrum, AGP and closed-system curves of one direction (see ``analyze``)."""
        result = {}
        if read_mode != direction or "time_us" not in self.data:
            warnings.warn("AGP and spectrum skipped: need an autocorrelation and recorded timing.",
                          stacklevel=3)
            return result
        times = self.data["time_us"]
        correlation = correlations.get("C1_corrected", correlations["C1"])
        error = correlations["C1_err"]
        if background_start_us is not None:
            connected, fit = subtract_background(times, correlation, error, background_start_us)
            result.update(background_amplitude=np.asarray(fit["amplitude"]),
                          background_rate_per_us=np.asarray(fit["rate_per_us"]),
                          background_start_us=np.asarray(float(background_start_us)))
        frequency_khz = spectrum_frequencies_khz(times)
        spectrum, spectrum_err = spectral_function(
            times, correlation if background_start_us is None else connected, error,
            frequency_khz, window)
        result.update(frequency_khz=frequency_khz, spectrum=spectrum, spectrum_err=spectrum_err)
        if background_start_us is not None:
            result["spectrum_with_background"] = spectral_function(
                times, correlation, error, frequency_khz, window)[0]

        couplings = self.recorded_couplings_mhz()
        if couplings is None:
            warnings.warn("AGP skipped: needs recorded couplings.", stacklevel=3)
            return result
        g_mhz = float(np.mean(np.abs(couplings)))
        mu_khz = np.atleast_1d(np.asarray(self.DEFAULT_MU_KHZ if mu is None else mu, dtype=float))
        factors = correlations.get("C1_calibration_factors")
        scale = (2 * np.pi * g_mhz)**2  # agp stores dimensionless g^2 ||A_mu||^2
        dimension = sector_dimension(self.photon_sector_number, 1 + len(self.swap_stors))

        def estimate(lifetime_us):
            weights = scale * np.array([agp_kernel_weights(times, cutoff / 1000, lifetime_us)
                                        for cutoff in mu_khz])
            variance = weights**2 @ error**2
            if factors is not None:
                variance = variance + ((weights @ factors)**2).sum(axis=-1)
            return weights, weights @ correlation, variance

        kernel, agp, variance = estimate(None)
        result.update(agp_mu=mu_khz, agp=agp, agp_err=np.sqrt(variance),
                      coupling_mhz=np.asarray(g_mhz),
                      mu_gld_khz=np.asarray(1000 * g_mhz * (1 + len(self.swap_stors)) / dimension))
        if background_start_us is not None:
            result.update(agp_connected=kernel @ connected, agp_connected_err=np.sqrt(variance))
        if t1_us is not None:
            _, value, variance = estimate(t1_us)
            if t1_err_us:
                step = 1e-4 * t1_us
                slope = (estimate(t1_us + step)[1] - estimate(t1_us - step)[1]) / (2 * step)
                variance = variance + (slope * t1_err_us)**2
            result.update(agp_t1=value, agp_t1_err=np.sqrt(variance),
                          t1_us=np.asarray(float(t1_us)),
                          t1_err_us=np.asarray(float(t1_err_us or 0)))

        kerr = self.recorded_kerr_mhz() if kerr_mhz is None else float(kerr_mhz)
        if kerr is None:
            warnings.warn("Theory skipped: no Kerr recorded; give kerr_mhz.", stacklevel=3)
            return result
        differences, weights = self.theory_spectrum(kerr_mhz=kerr, direction=direction)
        theory = two_time_correlation(differences, weights, times)
        # Against a background-subtracted S, the theory without its DC part (the connected C_1).
        dc = split_dc(differences, weights)[0] if background_start_us is not None else 0.
        result.update(C1_theory=theory, agp_theory_window=kernel @ theory,
                      agp_theory=spectral_agp(differences, weights, mu_khz / 1000, g_mhz),
                      theory_kerr_mhz=np.asarray(kerr),
                      spectrum_theory=spectral_function(
                          times, theory - dc, np.zeros(len(theory)), frequency_khz, window)[0])
        return result

    def assembled_attrs(self):
        """The analysis settings of the saved curves (cutoffs, window, background, T1, Kerr)."""
        return dict(analysis=getattr(self, "analysis", {}))

    def manifest_parameters(self):
        return dict(super().manifest_parameters(), photon_sector_number=self.photon_sector_number,
                    direction=self.direction, ro_stor=self.ro_stor, disorder_khz=self.disorder_khz)


class CentralBosonAGPDisorderScan(AGPDisplayMixin, AssembledExperiment):
    """One ``CentralBosonAGPExperiment`` per disorder strength W, as C_k(W, t) maps.

    Acquire all of it with ``from_pattern(...).acquire(runner, name)``: W by W,
    at most ``batch_size`` jobs waiting in the queue, so other users' jobs run
    between them; each W is analyzed and saved as soon as its jobs are in, and
    the scan at the end. A stopped run keeps its finished W:
    ``from_saved_parts(name, directory)``. Or combine saved or loaded
    ``CentralBosonAGPExperiment`` parts with ``from_children``; ``save(name)``
    saves the parts that are not saved yet first.

    ``data`` and the assembled HDF5, rows sorted by W: ``disorder_khz`` (W,),
    ``cycles``, ``time_us`` (when every part has it), ``detunings`` (W, storages),
    and ``C1``, ``C2``, ``C1_err``, ``C2_err``, ``C1_theory``, with ``C1_corrected``
    and ``C2_corrected`` when every part is corrected, each (W, cycles). The
    parts' curves on their shared axes: ``agp_mu`` (mu,) in kHz with ``agp``,
    ``agp_err``, ``agp_t1``, ``agp_t1_err``, ``agp_connected``, ``agp_theory``,
    ``agp_theory_window`` (W, mu) and ``mu_gld_khz`` (W,); ``frequency_khz`` (f,)
    with ``spectrum``, ``spectrum_err``, ``spectrum_with_background``,
    ``spectrum_theory`` (W, f), and ``direction``. The HDF5 attribute ``analysis``
    holds the settings. Displays: ``display()`` and its stages (``agp_display``),
    and ``display_agp``, the AGP against W.

    The HDF5 also holds each W's ``analysis_inputs()``, stacked over W, as
    ``inputs_<key>``, and the attributes ``parameters`` and ``part_job_ids``:
    ``from_h5file`` makes parts from them that ``analyze()`` without the jobs.
    """

    child_class = CentralBosonAGPExperiment
    HAS_W_AXIS = True
    INPUT_PREFIX = "inputs_"
    SHARED = ("photon_sector_number", "direction", "ro_stor", "swap_stors", "cycles")
    AGP_KEYS = ("agp", "agp_err", "agp_t1", "agp_t1_err", "agp_theory", "agp_theory_window")
    BACKGROUND_KEYS = ("agp_connected", "agp_connected_err", "background_amplitude",
                       "background_rate_per_us")
    SPECTRUM_KEYS = ("spectrum", "spectrum_err", "spectrum_with_background", "spectrum_theory")

    def __init__(self, parts, notes=""):
        super().__init__(notes=notes)
        parts = list(parts)
        if not parts:
            raise ValueError("a disorder scan needs at least one CentralBosonAGPExperiment")
        for part in parts:
            if not isinstance(part, self.child_class):
                raise TypeError(f"{part!r} is not a {self.child_class.__name__}")
            for name in self.SHARED:
                if getattr(part, name) != getattr(parts[0], name):
                    raise ValueError(f"the parts have different {name}")
        self.children = sorted(parts, key=lambda part: part.disorder_khz)

    @classmethod
    def from_pattern(cls, disorder_khz, pattern, photon_sector_number, direction, swap_stors,
                     cycles, ro_stor=None, calibration=None, notes=""):
        """Plan a scan: detunings(W) = 1e-3 * W * pattern (MHz), pattern scaled to unit RMS."""
        pattern = np.asarray(pattern, dtype=float)
        rms = np.sqrt(np.mean(pattern**2)) if pattern.size else 0.
        if rms > 0:
            pattern = pattern / rms
        elif any(strength != 0 for strength in disorder_khz):
            raise ValueError("nonzero disorder needs a nonzero pattern")
        parts = [CentralBosonAGPExperiment(photon_sector_number, direction, swap_stors, cycles,
                                           (1e-3 * strength * pattern).tolist(), ro_stor=ro_stor,
                                           disorder_khz=strength, calibration=calibration,
                                           notes=notes)
                 for strength in disorder_khz]
        return cls(parts, notes=notes)

    @classmethod
    def from_children(cls, children, job_ids=(), notes="", **kwargs):
        """Combine saved or loaded CentralBosonAGPExperiments, one per W."""
        scan = cls(children, notes=notes)
        scan.job_ids = list(job_ids)
        return scan

    @classmethod
    def from_job_files(cls, paths, direction, complete_only=True, notes=""):
        """Assemble population job files of one direction, for a scan still running or never saved.

        Only autocorrelation jobs (read mode = ``direction``) are used. They are
        grouped into parts by photon number, storages, cycles and detunings. With
        ``complete_only``, a W whose direction sector is not complete yet is left
        out with a warning.
        """
        groups = {}
        for path in paths:
            job = FockPopulationExperiment.from_h5file(path, load_shots=False)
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
                parts.append(CentralBosonAGPExperiment.from_children(
                    jobs, job_ids=job_ids, direction=direction,
                    disorder_khz=round(rms_khz(key[-1]), 6)))  # the detuning RMS, without float noise
            except ValueError as error:
                if not complete_only:
                    raise
                warnings.warn(f"left out W = {rms_khz(key[-1]):g} kHz ({len(jobs)} jobs): {error}",
                              stacklevel=2)
        return cls(parts, notes=notes)

    def job_overrides(self):
        return [override for part in self.children for override in part.job_overrides()]

    def acquire(self, runner, name, analyze_kwargs=None, directory=None, batch_size=10,
                **execute_kwargs):
        """Acquire W by W; analyze and save each W when its jobs are in, then the scan.

        One ``runner.execute`` per W, at most ``batch_size`` jobs waiting in the
        queue. ``name`` names the scan and its parts (see ``save``); all names
        are checked before the first job when the runner's station gives the
        experiment folder, else before the first save. ``analyze_kwargs`` go
        to every ``analyze`` (``mu``, ``t1_us``, ``background_start_us``, ...).
        If the run stops, the finished W are saved: ``from_saved_parts(name)``.
        -> the scan manifest path.
        """
        if runner.ExptClass is not FockPopulationExperiment:
            raise TypeError(f"runner.ExptClass is {runner.ExptClass.__name__}; "
                            f"{type(self).__name__} needs FockPopulationExperiment")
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

    def _check_names(self, name, directory):
        """Raise before anything is written if the scan or an unsaved part name is taken."""
        named_stem(type(self).__name__, name, directory)
        for part in self.children:
            if part.manifest_path is None:
                named_stem(type(part).__name__, part_name(name, part.disorder_khz), directory)

    @classmethod
    def from_saved_parts(cls, name, directory, notes=""):
        """-> the scan of the parts saved under ``name`` in ``directory`` (after a stopped run)."""
        paths = sorted(Path(directory).glob(f"{cls.child_class.__name__}_{name}_W*kHz.yaml"))
        if not paths:
            raise FileNotFoundError(f"no saved parts of {name!r} in {directory}")
        parts = [cls.child_class.from_manifest(path) for path in paths]
        return cls.from_children(parts, job_ids=[i for part in parts for i in part.job_ids],
                                 notes=notes)

    def analyze(self, mu=None, t1_us=None, t1_err_us=None, kerr_mhz=None,
                background_start_us=None, window="hann", **kwargs):
        """Analyze every W (see ``CentralBosonAGPExperiment.analyze``) and stack its curves.

        The parts share their axes (``agp_mu``, ``frequency_khz``), so the scan
        only stacks: (W, mu) and (W, f) maps.
        """
        for part in self.children:
            part.analyze(mu=mu, t1_us=t1_us, t1_err_us=t1_err_us, kerr_mhz=kerr_mhz,
                         background_start_us=background_start_us, window=window, **kwargs)
        self.analysis = self.children[0].analysis
        return self._stack()

    def analyze_correlations(self, **kwargs):
        """``analyze_correlations`` of every W (no settings), stacked: C_k(W, t) only. -> data."""
        for part in self.children:
            part.analyze_correlations(**kwargs)
        return self._stack()

    def _stack(self):
        """Stack the parts' curves into ``data``: (W, ...) rows on the shared axes."""
        parts = [part.data for part in self.children]
        data = dict(disorder_khz=np.asarray([part.disorder_khz for part in self.children]),
                    cycles=np.asarray(parts[0]["cycles"]),
                    detunings=np.asarray([part["detunings"] for part in parts]))
        if all("time_us" in part for part in parts):
            data["time_us"] = np.asarray(parts[0]["time_us"])
        if "direction" in parts[0]:
            data["direction"] = np.asarray(parts[0]["direction"])
        keys = ["C1", "C2", "C1_err", "C2_err", "C1_theory", "coupling_mhz"]
        if all("C1_corrected" in part for part in parts):
            keys += ["C1_corrected", "C2_corrected"]
        for axis, curves in (("frequency_khz", self.SPECTRUM_KEYS),
                             ("agp_mu", self.AGP_KEYS + self.BACKGROUND_KEYS + ("mu_gld_khz",))):
            if all(axis in part for part in parts):
                values = [np.asarray(part[axis]) for part in parts]
                if any(v.shape != values[0].shape or not np.allclose(v, values[0]) for v in values):
                    raise ValueError(f"the parts have different {axis}")
                data[axis] = values[0]
                keys += list(curves)
        for key in keys:
            if all(key in part for part in parts):
                data[key] = np.asarray([part[key] for part in parts])
        self.data = AttrDict(data)
        return self.data

    def summary(self):
        """-> a short text: the settings the parts share, then one line per W."""
        first = self.children[0]
        if "time_us" not in first.data:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                first.analyze()
        source = scan_stem(self.manifest_path) if self.manifest_path else "(not saved)"
        cycles = np.asarray(first.cycles)
        steps = np.unique(np.diff(cycles))
        step = f"step {steps[0]:g}" if len(steps) == 1 else "uneven steps"
        couplings, kerr = first.recorded_couplings_mhz(), first.recorded_kerr_mhz()
        lines = [f"{type(self).__name__} {source}" + (f": {self.notes}" if self.notes else ""),
                 f"N = {first.photon_sector_number}, direction {mode_name(first.direction)}, "
                 f"storages {list(first.swap_stors)}, cycles {cycles[0]}-{cycles[-1]} {step} "
                 f"({len(cycles)}), T = {first.data['time_us'][-1]:.1f} us",
                 "g = " + ("not recorded" if couplings is None
                           else f"{1e3 * np.mean(np.abs(couplings)):.2f} kHz")
                 + ", K = " + ("not recorded" if kerr is None else f"{1e3 * kerr:.2f} kHz")]
        try:
            pattern = self.disorder_pattern()
            lines.append("pattern (unit RMS): " + ("W = 0 only" if pattern is None
                                                   else np.array2string(pattern, precision=3)))
        except ValueError:
            lines.append("pattern: the parts do not share one")
        lines.append(f"{'W (kHz)':>8}  {'jobs':<46} detunings (kHz)")
        for part in self.children:
            ids = sorted(part.job_ids)
            jobs = f"{len(ids)}: {ids[0]} .. {ids[-1]}" if ids else "none recorded"
            lines.append(f"{part.disorder_khz:8g}  {jobs:<46} "
                         + " ".join(f"{1e3 * value:7.1f}" for value in part.detunings))
        return "\n".join(lines)

    def disorder_pattern(self):
        """-> the unit-RMS detuning pattern of the scan (MHz per kHz of W), or None at W = 0 only."""
        nonzero = [part for part in self.children if part.disorder_khz]
        if not nonzero:
            return None
        patterns = [np.asarray(part.detunings) / (1e-3 * part.disorder_khz) for part in nonzero]
        if any(not np.allclose(pattern, patterns[0], atol=1e-9) for pattern in patterns):
            raise ValueError("the parts do not share one disorder pattern")
        return patterns[0]

    def theory_agp(self, disorder_khz, mu=None, kerr_mhz=None, direction=None):
        """-> the infinite-time closed-system AGP (W, mu) at any ``disorder_khz``.

        On the scan's disorder pattern and recorded couplings, for ``direction``
        (default the first). ``mu`` and ``kerr_mhz`` default to those of the
        last ``analyze()``.
        """
        cutoffs = np.atleast_1d(self.data["agp_mu"] if mu is None else mu).astype(float)
        part = self.children[0]
        directions = self._directions()
        direction = directions[0] if direction is None else int(direction)
        if kerr_mhz is None and "theory_kerr_mhz" in part.data:
            kerr_mhz = float(np.ravel(part.data["theory_kerr_mhz"])[directions.index(direction)])
        pattern = self.disorder_pattern()
        g_mhz = float(np.mean(np.abs(part.recorded_couplings_mhz())))
        values = []
        for strength in np.atleast_1d(disorder_khz):
            if pattern is None and strength:
                raise ValueError("the scan has only W = 0; no pattern to scale")
            detunings = np.zeros(len(part.swap_stors)) if pattern is None else 1e-3 * strength * pattern
            differences, weights = part.theory_spectrum(detunings, kerr_mhz, direction)
            values.append(spectral_agp(differences, weights, cutoffs / 1000, g_mhz))
        return np.asarray(values)

    def _stages(self, raw, theory, mu):
        return [*super()._stages(raw, theory, mu),
                ("agp", lambda: self.display_agp(mu=mu, theory=theory))]

    @_small_text
    def display_agp(self, mu=None, theory=True, yscale="linear"):
        """The AGP against W, one panel per direction (rows) and cutoff (columns). -> Figure.

        The last stage of ``display()``. Measured with shot and calibration
        errors; T1-compensated and background-subtracted when analyzed so;
        crosses: the closed system over the same window; dashed, with the jobs
        loaded: the infinite-time closed system. ``mu`` in kHz (default
        ``shown_cutoffs``). ``yscale``: "linear" or "log".
        """
        if "agp" not in self.data and "agp_list" in self.data:  # files saved before 2026-10-24
            fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
            ax.plot(self.data["disorder_khz"], self.data["agp_list"], "o-")
            ax.set(xlabel="Disorder RMS (kHz)", ylabel=AGP_LABEL)
            return fig
        if "agp" not in self.data:
            raise MissingStageData("no agp: analyze with recorded couplings and timing")
        cutoffs = np.asarray(self.data["agp_mu"])
        columns = [int(np.argmin(abs(cutoffs - value))) for value in self.shown_cutoffs(mu)]
        strengths, directions = self._strengths(), self._directions()
        dense = np.linspace(0, strengths.max(), 121)
        estimators = [("agp", "o-", "measured"), ("agp_t1", "s-", "local T1 compensated"),
                      ("agp_connected", "D-", "background subtracted")]
        fig, axes = _grid_figure(len(directions), len(columns), (3., 2.4), sharex=True)
        for row, direction in enumerate(directions):
            for ax, column in zip(axes[row], columns):
                for key, fmt, label in estimators:
                    if key in self.data:
                        ax.errorbar(strengths, self._grid(key)[:, row, column],
                                    self._grid(f"{key}_err")[:, row, column], fmt=fmt, ms=4,
                                    capsize=2, label=label)
                if "agp_theory_window" in self.data:
                    ax.plot(strengths, self._grid("agp_theory_window")[:, row, column], "x:",
                            color="gray", label="closed system, same window")
                if theory and self.children and "agp_theory" in self.data:
                    try:
                        curve = self.theory_agp(dense, mu=cutoffs[column], direction=direction)
                    except ValueError:  # no shared disorder pattern, or W = 0 only
                        curve = None
                    if curve is not None:
                        ax.plot(dense, curve[:, 0], "k--", lw=1, label="closed system, infinite time")
                title = rf"$\mu$ = {cutoffs[column]:g} kHz"
                ax.set(title=title if direction is None else f"{mode_name(direction)}, {title}",
                       xlabel="Disorder RMS (kHz)", yscale=yscale)
            axes[row, 0].set_ylabel(AGP_LABEL)
        axes[0, 0].legend()
        fig.suptitle(f"{type(self).__name__}: AGP against W")
        return fig

    # -- persistence ------------------------------------------------------

    @classmethod
    def from_h5file(cls, path):
        """-> the scan from its HDF5 alone: one file, no job files.

        With the analysis inputs (saved since 2026-11-10), the parts are made
        from them and ``analyze()`` works with any settings; ``data`` holds the
        curves of the saved analysis. An older file gives the saved arrays only
        (``display()`` of what was saved); ``rewrite_h5`` saves it again.
        """
        arrays, attrs = read_assembled_h5(path)
        inputs = {key[len(cls.INPUT_PREFIX):]: value for key, value in arrays.items()
                  if key.startswith(cls.INPUT_PREFIX)}
        if not inputs or "parameters" not in attrs:
            return assembled_from_h5file(cls, path)
        parameters = json.loads(attrs["parameters"])
        job_ids = json.loads(attrs.get("part_job_ids", "[]"))
        shared = {("direction" if name == "directions" else name): parameters[name]
                  for name in cls.SHARED}
        parts = []
        for index, strength in enumerate(parameters["disorder_khz"]):
            part = cls.child_class(detunings=np.asarray(inputs["detunings"][index]).tolist(),
                                   disorder_khz=strength, **shared)
            part.frozen_inputs = {key: value[index] for key, value in inputs.items()}
            part.job_ids = list(job_ids[index]) if index < len(job_ids) else []
            parts.append(part)
        scan = cls(parts, notes=attrs.get("notes", ""))
        scan.job_ids = [job for ids in job_ids for job in ids]
        scan.data = AttrDict({key: value for key, value in arrays.items()
                              if not key.startswith(cls.INPUT_PREFIX)})
        scan.analysis = json.loads(attrs["analysis"]) if "analysis" in attrs else {}
        scan.attrs = decoded_attrs(attrs)
        scan.fname = str(path)
        scan.manifest_path = Path(path).with_name(attrs["manifest"]) if "manifest" in attrs else None
        return scan

    def rewrite_h5(self, retired_dir=None):
        """Write the HDF5 of this saved scan again, with the analysis inputs. -> its path.

        For scans saved before the inputs were kept: ``from_manifest`` (reads
        every job file once), ``analyze(...)``, ``rewrite_h5()``. The old HDF5 is
        not deleted: it moves to ``retired_dir`` (default
        ``<experiment>/assembled_data_old_<YYYYMMDD>``, beside ``assembled_data``),
        and a new one of the same name takes its place. A file of that name in
        ``retired_dir`` is never overwritten. The manifest and the parts' files are
        not touched.
        """
        if self.manifest_path is None:
            raise ValueError("not saved: use save(name)")
        if not all(part.children for part in self.children):
            raise ValueError("rewrite_h5 needs the jobs: load with from_manifest")
        if not self.data:
            self.analyze()
        manifest = read_manifest(self.manifest_path)
        path = Path(self.manifest_path).with_name(manifest["assembled_h5"])
        if retired_dir is None:
            retired_dir = path.parent.with_name(
                f"{ASSEMBLED_DIR}_old_{datetime.now().strftime('%Y%m%d')}")
        retired = Path(retired_dir) / path.name
        if path.exists() and retired.exists():
            raise FileExistsError(f"{retired} exists; give another retired_dir")
        new = path.with_name(path.name + ".new")
        write_assembled_h5(new, self.assembled_arrays(), {
            "class": type(self).__name__, "manifest": Path(self.manifest_path).name,
            "code_version": code_version(), **self.assembled_attrs()})
        if path.exists():
            retired.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(path, retired)
        new.rename(path)
        return path

    def save(self, name, directory=None, notes=None):
        """Save the parts that are not saved yet, then this scan. -> the manifest path.

        The scan is ``CentralBosonAGPDisorderScan_<name>``, a part
        ``CentralBosonAGPExperiment_<name>_W<W>kHz`` (``p`` for a decimal
        point). All names are checked before anything is written. A scan from
        ``from_h5file`` has no jobs and cannot be saved under a new name.
        """
        if not all(part.children or part.manifest_path for part in self.children):
            raise ValueError("parts without jobs cannot be saved; load with from_manifest")
        if directory is None:
            directory = experiment_root(self.children[0].children[0].fname) / ASSEMBLED_DIR
        self._check_names(name, directory)
        for part in [part for part in self.children if part.manifest_path is None]:
            if not part.data:
                part.analyze()
            part.save(part_name(name, part.disorder_khz), directory=directory)
        if not self.data:
            self.analyze()
        return super().save(name, directory=directory, notes=notes)

    def _child_files(self):
        """-> the parts' manifests."""
        return [part.manifest_path for part in self.children]

    @classmethod
    def _load_children(cls, manifest):
        return [cls.child_class.from_manifest(path) for path in manifest["raw_files"]]

    def manifest_parameters(self):
        first = self.children[0]
        return dict(disorder_khz=[part.disorder_khz for part in self.children],
                    **{name: getattr(first, name) for name in self.SHARED})

    # A saved scan is a data set with a vault note (docs/dataset_notes.md).
    vault_dataset = True

    @classmethod
    def vault_properties(cls, parameters, first_job):
        """-> the AGP properties of a data set note (``vault_properties``)."""
        return vault_properties(parameters, first_job)

    def assembled_arrays(self):
        """The stacked curves, and each W's analysis inputs as ``inputs_<key>`` (W, ...)."""
        arrays = dict(self.data)
        per_part = [part.analysis_inputs() for part in self.children]
        for key in per_part[0]:
            if all(key in inputs for inputs in per_part):
                arrays[self.INPUT_PREFIX + key] = np.stack([inputs[key] for inputs in per_part])
        return arrays

    def assembled_attrs(self):
        """The analysis settings of the saved curves, the parameters and each W's job IDs."""
        return dict(analysis=getattr(self, "analysis", {}), parameters=self.manifest_parameters(),
                    part_job_ids=[list(part.job_ids) for part in self.children], notes=self.notes)


########################################################################
# Data sets: find, load and compare disorder scans.
########################################################################

# The data sets are notes in the vault, <vault>/Lab/datasets/AGP/ (experiments.vault_datasets,
# docs/dataset_notes.md). Before 2026-12-01 they were analysis_notebooks/datasets/agp_scans.yaml.
SCAN_PROJECT = "AGP"
SCAN_CLASS = "CentralBosonAGPDisorderScan"


def part_name(name, disorder_khz):
    """-> the name of one W of the scan ``name``: ``<name>_W120kHz``, ``<name>_W0p5kHz``."""
    return f"{name}_W{float(disorder_khz):g}kHz".replace(".", "p").replace("-", "m")


def scan_stem(path):
    """-> the short name of a scan manifest: its name, ``CentralBosonAGPDisorderScan_<name>``.

    Files saved before names were required (``<time stamp>_CentralBosonAGPDisorderScan[_2]``)
    give their time stamp.
    """
    stem = Path(path).stem
    if stem.startswith(SCAN_CLASS + "_"):
        return stem[len(SCAN_CLASS) + 1:]
    return stem.replace("_" + SCAN_CLASS, "")


def registered_scans(statuses=("current",), classes=(SCAN_CLASS,)):
    """-> {key: entry} of the AGP data set notes in the vault, sorted by key.

    Only notes with a ``status`` in ``statuses`` and a ``class`` in ``classes`` (None:
    all). The default is the data sets ``load_scan`` can load on this branch that are
    in use. ``entry`` is the note's properties, with ``key``, ``path`` and ``label``
    (the first paragraph of its Purpose).
    """
    table = vault_datasets.dataset_notes(SCAN_PROJECT)
    entries = {}
    for row in table.to_dict("records") if len(table) else []:
        if statuses is not None and row.get("status") not in statuses:
            continue
        if classes is not None and row.get("class") not in classes:
            continue
        entries[row["key"]] = dict(row, label=row.get("purpose", ""))
    return dict(sorted(entries.items()))


def _job_range(ids):
    ids = sorted(ids)
    return f"{ids[0]} .. {ids[-1]}" if ids else ""


def list_scans(folder):
    """-> a table (pandas DataFrame) of the disorder-scan manifests in an experiment folder.

    Reads only the manifests, so it is fast. ``folder`` is the experiment folder
    or its ``assembled_data``, below the data root or a path from any machine
    (``experiments.data_paths.locate``). ``part_of`` names a scan in the same
    folder whose jobs include all of this one's: then this one is a subset.
    """
    import pandas as pd

    folder = locate(folder)
    if (folder / "assembled_data").is_dir():
        folder = folder / "assembled_data"
    rows, jobs = [], {}
    for path in sorted(folder.glob(f"*{SCAN_CLASS}*.yaml")):
        manifest = read_manifest(path)
        stem = scan_stem(path)
        jobs[stem] = set()
        for part in manifest["raw_files"]:
            with open(part, encoding="utf-8") as handle:
                jobs[stem] |= set(yaml.safe_load(handle).get("job_ids", []))
        p = manifest["parameters"]
        cycles = np.asarray(p["cycles"])
        rows.append(dict(scan=stem, direction=mode_name(p["direction"]),
                         W_khz=p["disorder_khz"], cycles=f"{cycles[0]}-{cycles[-1]} ({len(cycles)})",
                         jobs=len(jobs[stem]), job_range=_job_range(jobs[stem]),
                         notes=manifest.get("notes", ""), manifest=str(path)))
    for row in rows:
        supersets = [other for other, ids in jobs.items()
                     if other != row["scan"] and jobs[row["scan"]] < ids]
        row["part_of"] = ", ".join(supersets)
    return pd.DataFrame(rows)


def scan_manifest(source):
    """-> the manifest, on this machine, of a data set key (a note name or alias in the vault,
    any status) or of a manifest path from any machine."""
    if isinstance(source, str) and "/" not in source and "\\" not in source and not source.endswith(".yaml"):
        return vault_datasets.manifest_path(source, SCAN_PROJECT)
    return locate(source)


def load_scan(source, jobs=False):
    """-> a ``CentralBosonAGPDisorderScan`` from a data set key (``scan_manifest``) or a manifest path.

    From the scan HDF5 alone when it holds the analysis inputs (one small file;
    ``analyze()`` works): ``data`` has the saved analysis. Else, or with
    ``jobs=True``, from the manifest: every job file is read (minutes over SMB),
    and ``data`` is empty until ``analyze()``.
    """
    path = scan_manifest(source)
    if not jobs:
        h5_path = path.with_suffix(".h5")
        if h5_path.is_file():
            scan = CentralBosonAGPDisorderScan.from_h5file(h5_path)
            if scan.children:
                return scan
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Calibration file not found")
        return CentralBosonAGPDisorderScan.from_manifest(path)


def load_scans(*keys, jobs=False):
    """-> {key: scan} for data set keys (``registered_scans()`` when none is given); see ``load_scan``."""
    return {key: load_scan(key, jobs=jobs) for key in (keys or registered_scans())}


# Lab book Q5: the part of the decaying-DC term of C_1 left after the background subtraction.
DC_SYSTEMATIC = 0.13


def agp_table(scans, mu, systematic=DC_SYSTEMATIC, usable_fraction=0.3, late_us=5.):
    """-> one row per (scan, W, mu) of analyzed scans (pandas DataFrame), measured against the models.

    ``scans``: {label: scan}, each analyzed with ``background_start_us`` at every
    ``mu`` (kHz). Columns: ``scan``, ``probe`` (M1, S5, ...), ``W``, ``mu``;
    ``value`` (``agp_connected``) and ``noise`` (shot + calibration); ``dc_term``,
    the kernel integral of the fitted background A e^{-rate t}; ``total`` =
    hypot(noise, ``systematic`` x dc_term); ``usable`` when total <
    ``usable_fraction`` x |value|; ``theory`` (closed system, infinite time, at the
    analyzed Kerr) and ``free`` (the same at K = 0); ``signal``, std of C_1 minus
    the background over the median shot error for t > ``late_us``; ``start``,
    C1_corrected / C1_theory at t = 0; ``tau`` = 1 / rate (us).
    """
    import pandas as pd

    rows = []
    cutoffs = np.atleast_1d(np.asarray(mu, dtype=float))
    for label, scan in scans.items():
        data = scan.data
        if "agp_connected" not in data:
            raise ValueError(f"{label}: analyze with background_start_us first")
        analyzed = np.asarray(data["agp_mu"])
        columns = []
        for cutoff in cutoffs:
            match = np.flatnonzero(np.isclose(analyzed, cutoff))
            if not match.size:
                raise ValueError(f"{label} was not analyzed at mu = {cutoff:g} kHz")
            columns.append(int(match[0]))
        strengths = np.asarray(data["disorder_khz"], dtype=float)
        free = scan.theory_agp(strengths, mu=cutoffs, kerr_mhz=0.)
        times = np.asarray(data["time_us"])
        late = times > late_us
        corrected = np.asarray(data.get("C1_corrected", data["C1"]))
        probe = mode_name(np.ravel(data["direction"])[0])
        for i, strength in enumerate(strengths):
            g = float(np.ravel(data["coupling_mhz"])[i])
            amplitude = float(np.ravel(data["background_amplitude"])[i])
            rate = float(np.ravel(data["background_rate_per_us"])[i])
            connected = corrected[i] - amplitude * np.exp(-rate * times)
            signal = np.std(connected[late]) / np.median(np.asarray(data["C1_err"])[i][late])
            start = corrected[i][0] / np.asarray(data["C1_theory"])[i][0]
            for j, (cutoff, column) in enumerate(zip(cutoffs, columns)):
                omega = 2 * np.pi * cutoff / 1e3
                dc_term = (2 * np.pi * g)**2 * amplitude * rate / (2 * omega * (omega + rate)**2)
                value = float(data["agp_connected"][i, column])
                noise = float(data["agp_connected_err"][i, column])
                total = float(np.hypot(noise, systematic * dc_term))
                rows.append(dict(scan=label, probe=probe, W=strength, mu=cutoff, value=value,
                                 noise=noise, dc_term=dc_term, total=total,
                                 usable=total < usable_fraction * abs(value),
                                 theory=float(data["agp_theory"][i, column]), free=float(free[i, j]),
                                 signal=signal, start=start,
                                 tau=1 / rate if rate > 0 else np.inf))
    return pd.DataFrame(rows)


def display_scans(scans, mu, estimator="agp_connected", theory=True, yscale="linear"):
    """AGP against W of several analyzed scans, one panel per cutoff. -> (fig, axes).

    ``scans``: {label: scan}, each analyzed at every ``mu`` (kHz). ``estimator``:
    ``agp_connected`` (needs ``analyze(background_start_us=...)``), ``agp`` or
    ``agp_t1``. Points: measured, with their errors. Dashed, same color: the
    infinite-time closed system on that scan's pattern, couplings and Kerr.
    """
    cutoffs = np.atleast_1d(np.asarray(mu, dtype=float))
    fig, axes = plt.subplots(1, len(cutoffs), figsize=(4.5 * len(cutoffs), 3.8), squeeze=False,
                             sharex=True, constrained_layout=True)
    for index, (label, scan) in enumerate(scans.items()):
        if estimator not in scan.data:
            raise ValueError(f"{label} has no {estimator}; analyze it first "
                             "(agp_connected needs background_start_us)")
        analyzed = np.asarray(scan.data["agp_mu"])
        strengths = np.asarray(scan.data["disorder_khz"])
        pattern = scan.disorder_pattern() if theory and scan.children else None
        for ax, cutoff in zip(axes[0], cutoffs):
            match = np.flatnonzero(np.isclose(analyzed, cutoff))
            if not match.size:
                raise ValueError(f"{label} was not analyzed at mu = {cutoff:g} kHz "
                                 f"(it has {analyzed.tolist()})")
            column = match[0]
            ax.errorbar(strengths, scan.data[estimator][:, column],
                        scan.data[f"{estimator}_err"][:, column], fmt="o", ms=4, capsize=2,
                        color=f"C{index}", label=label)
            if not theory or "agp_theory" not in scan.data:
                continue
            if pattern is None:  # W = 0 only, or no parts: the analyzed theory points
                ax.plot(strengths, scan.data["agp_theory"][:, column], "_", ms=12,
                        color=f"C{index}")
            else:
                dense = np.linspace(0, strengths.max(), 81)
                ax.plot(dense, scan.theory_agp(dense, mu=cutoff)[:, 0], "--", lw=1,
                        color=f"C{index}")
    for ax, cutoff in zip(axes[0], cutoffs):
        ax.set(title=rf"$\mu$ = {cutoff:g} kHz", xlabel="Disorder RMS W (kHz)", yscale=yscale)
    axes[0, 0].set_ylabel(r"$g^2\|A_\mu\|^2$" + f" ({estimator})")
    axes[0, 0].legend(fontsize=7, title="dashed: closed system", title_fontsize=7)
    return fig, axes[0]


########################################################################
# Vault data set notes (docs/dataset_notes.md)
########################################################################

# The AGP scan classes whose manifests ``vault_properties`` reads. The ensemble
# classes are on ``main`` only; with this list, ``experiments.vault_datasets`` can
# make their notes on a branch that does not have them.
VAULT_PROPERTY_CLASSES = (
    "CentralBosonAGPDisorderScan",
    "CentralBosonAGPSequentialDisorderScan",
    "CentralBosonAGPEnsembleDisorderScan",
    "CentralBosonAGPSequentialEnsembleDisorderScan",
)


def _number(value):
    value = float(value)
    return int(value) if value.is_integer() else value


def vault_properties(parameters, first_job):
    """-> the AGP properties of a data set note, from the manifest ``parameters`` and the
    ``job_record`` of the first job (``experiments.vault_datasets``).

    ``patterns``: the disorder patterns in the manifest, else the rows of the first job's
    ``disorder_detunings_mhz``, else 1 (one fixed pattern). ``herald``: the first job has
    a ``herald*`` or ``kept_fraction`` dataset.

    ``kerr_khz`` is None: a person writes it (the configs do not hold the Kerr yet).
    """
    directions = parameters.get("directions")
    if directions is None:
        directions = [parameters["direction"]] if "direction" in parameters else []
    disorder = [_number(w) for w in parameters.get("disorder_khz") or []]
    cycles = parameters.get("cycles") or []
    datasets = first_job.get("datasets") or {}
    patterns = parameters.get("disorder_patterns")
    if patterns is not None:
        patterns = len(patterns)
    elif len(datasets.get("disorder_detunings_mhz", ())) > 0:
        patterns = datasets["disorder_detunings_mhz"][0]
    else:
        patterns = 1
    derived = first_job.get("derived_params") or {}
    couplings = derived.get("couplings_MHz") or []
    return {
        "N": parameters.get("photon_sector_number"),
        "directions": [mode_name(d) for d in directions],
        "W_khz": disorder,
        "W_max_khz": max(disorder) if disorder else None,
        "cycles_max": int(max(cycles)) if len(cycles) else None,
        "patterns": int(patterns),
        "herald": any(name.startswith("herald") or name == "kept_fraction" for name in datasets),
        "g_khz": round(float(np.median(couplings)) * 1e3, 2) if couplings else None,
        "kerr_khz": None,
    }
