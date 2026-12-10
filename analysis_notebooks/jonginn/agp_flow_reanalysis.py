# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Multimode (direct remote)
#     language: python
#     name: multimode-direct
# ---

# %% [markdown]
# # AGP flow reanalysis
#
# Read completed **per-W assembled results**, each containing the full initial
# Fock-state measurement. These results have no independent JOB ID. Select them
# using their member JOB IDs (default), or their creation dates and saved names.
# Individual Fock JOB data are not reassembled. One raw metadata record per W
# supplies the recorded couplings and Kerr; raw IQ and shot arrays are not loaded.
#
# Run in order: settings -> load -> backend analysis -> plots.
# After editing MU_KHZ or BACKGROUND_START_US, rerun from "Analyze saved correlations" downward.
# Measured values use the saved calibrated correlations and the finite measured
# time window. Original and fitted-background-subtracted K/W results are kept
# separately. No T1/T2 inversion or tail completion is applied. Independent
# closed-system theory is only a comparison and never determines the subtraction.

# %%
# %load_ext autoreload
# %autoreload 2

from fnmatch import fnmatch
from pathlib import Path
import json

import h5py
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from slab import AttrDict

from experiments.assembled_data import read_manifest
from experiments.qsim.agp_sequential_ensemble import (
    CentralBosonAGPSequentialEnsembleDisorderScan,
    CentralBosonAGPSequentialEnsembleExperiment,
)
from fitting.qsim.agp import cosine_transform_weights, spectrum_frequencies_khz

# %% [markdown]
# ## Settings
#
# BASE_DIR is the experiment folder containing assembled_data/ and data/.
# JOB ID endpoints include the date and are inclusive. All member JOBs of a W
# must fall inside the selected ranges; a partially selected W is omitted.
# With SELECT_BY_JOB_ID=False, DATE_RANGE (inclusive dates) and EXPERIMENT_NAME
# are used instead. The name is the saved measurement name; '*' is a wildcard.
# If several saved copies reference identical JOBs, use the newest created copy.

# %%
SAVE_ASSEMBLED_DATA = True
BASE_DIR = Path(r"C:\experiments\agp_sequential_disorder_ensemble")

SELECT_BY_JOB_ID = True
JOB_ID_RANGES = [("JOB-20261120-00161", "JOB-20261121-00102")]
DATE_RANGE = ("2026-11-20", "2026-11-21")
EXPERIMENT_NAME = "agp_sequential_disorder_ensemble*"

MU_KHZ = [5.915, 10., 20., 30., 40, 50, 70]  # Cyclic frequency: tau_us = 1000 / (2*pi*mu_kHz).
BACKGROUND_START_US = 10.0 #30 # Fit t >= this time; None disables background subtraction.
ASSEMBLED_NAME = "agp_flow_at_Kerr_28KHz_20261121_longer"  # Choose a new name for each save.
SPECTRUM_MAX_KHZ = 150.
SPECTRUM_WINDOW = "raw"

# %% [markdown]
# ## Load completed per-W results
#
# Each W keeps its own calibration and original JOB provenance. Different Kerr,
# couplings, time grids or disorder ensembles form separate scan series.
# Ordinary from_manifest() would reopen every raw child; this loader reads the
# saved correlators instead. Do not call analyze() on these lightweight views.

# %%
def selected_assembled_results():
    """Select completed per-W YAML/HDF5 pairs, not whole-scan manifests."""
    prefix = CentralBosonAGPSequentialEnsembleExperiment.__name__ + "_"
    selected_by_jobs = {}
    for path in sorted((BASE_DIR / "assembled_data").glob(prefix + "*.yaml")):
        if not path.with_suffix(".h5").is_file():
            continue
        manifest = read_manifest(path)
        job_ids = manifest["job_ids"]
        if SELECT_BY_JOB_ID:
            include = bool(job_ids) and all(
                any(first <= job_id <= last for first, last in JOB_ID_RANGES)
                for job_id in job_ids)
        else:
            created_date = manifest["created"][:10]
            saved_name = path.stem[len(prefix):]
            include = (DATE_RANGE[0] <= created_date <= DATE_RANGE[1]
                       and fnmatch(saved_name, EXPERIMENT_NAME))
        if include:
            identity = tuple(sorted(job_ids))
            previous = selected_by_jobs.get(identity)
            if previous is None or manifest["created"] > previous[1]["created"]:
                selected_by_jobs[identity] = (path, manifest)
            if previous is not None:
                print(f"Same member JOBs: using {selected_by_jobs[identity][0].name}")
    return list(selected_by_jobs.values())


def validate_assembled_selection(selected_results):
    """Stop before plotting if the directory or selection matched no results."""
    if not selected_results:
        raise FileNotFoundError("No completed per-W results matched BASE_DIR and the selection settings.")


def load_assembled_scans(selected_results):
    """Hydrate saved parts and group compatible parts without loading shots."""
    grouped_parts = {}
    for path, manifest in selected_results:
        part = CentralBosonAGPSequentialEnsembleExperiment(
            **manifest["parameters"], notes=manifest.get("notes", ""))
        with h5py.File(path.with_suffix(".h5"), "r") as handle:
            part.data = AttrDict({name: handle[name][()] for name in handle
                                  if name not in ("readout_labels", "herald_keep")})
            part.analysis = json.loads(handle.attrs.get("analysis", "{}"))
        # Read only metadata from one constituent JOB, never its data arrays.
        with h5py.File(manifest["raw_files"][0], "r") as handle:
            derived = json.loads(handle.attrs["derived_params"])
            config = json.loads(handle.attrs["config"])
        part.data["couplings_mhz"] = np.asarray(derived["couplings_MHz"])[
            np.asarray(part.swap_stors) - 1]
        part.data["recorded_kerr_mhz"] = np.asarray(
            config["device"]["manipulate"]["kerr"]).reshape(-1)[0]
        part.manifest_path, part.job_ids = path, manifest["job_ids"]
        shared_settings = [getattr(part, name)
                           for name in CentralBosonAGPSequentialEnsembleDisorderScan.SHARED]
        signature = (float(part.data["recorded_kerr_mhz"]),
                     tuple(part.data["couplings_mhz"]), float(derived["floquet_cycle_us"]),
                     json.dumps(shared_settings))
        grouped_parts.setdefault(signature, []).append(part)
        print(f"K = {1000 * signature[0]:.3f}, W = {part.disorder_khz:g} kHz | "
              f"{min(part.job_ids)} .. {max(part.job_ids)}")
    scans = []
    for _, compatible_parts in sorted(grouped_parts.items()):
        # Genuine repeated W measurements have different JOBs: keep separate series.
        separate_series = []
        for part in sorted(compatible_parts, key=lambda point: (point.disorder_khz, min(point.job_ids))):
            for series_parts in separate_series:
                if part.disorder_khz not in [point.disorder_khz for point in series_parts]:
                    series_parts.append(part)
                    break
            else:
                separate_series.append([part])
        for series_parts in separate_series:
            scans.append(CentralBosonAGPSequentialEnsembleDisorderScan.from_children(
                series_parts, job_ids=[job_id for part in series_parts for job_id in part.job_ids]))
    return scans


selected_results = selected_assembled_results()
validate_assembled_selection(selected_results)
scans = load_assembled_scans(selected_results)
parts = [part for scan in scans for part in scan.children]
print(f"Selected {len(parts)} completed W points in {len(scans)} scan series.")

# %% [markdown] jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# ### if want to override this with the already assembled YAML

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# SCAN_YAML = "CentralBosonAGPSequentialEnsembleDisorderScan_agp_flow_reanalysis_20261118_series1.yaml"

# scan_manifest = read_manifest(BASE_DIR / "assembled_data" / SCAN_YAML)
# selected_results = [
#     (Path(path), read_manifest(path))
#     for path in scan_manifest["raw_files"]
# ]

# scans = load_assembled_scans(selected_results)
# parts = [part for scan in scans for part in scan.children]
# print("Loaded W (kHz):", [part.disorder_khz for part in parts])

# %% [markdown]
# ## Analyze saved correlations
#
# Fit A*exp(-rate*t) to the saved KK, KW and WW correlations for
# t >= BACKGROUND_START_US through the Experiment backend, reusing subtract_background.
# These are aggregate-correlator fits, not individual Fock-row corrections.
# Signed amplitudes are allowed. Nondecaying or failed fits leave the corrected
# component unavailable (NaN); they never silently fall back to the original.
# Parameters and covariance are retained. The fitted lifetime is not a measured T1.
# Each analysis call fits once per W, then integrates all selected cutoffs.
# Plot controls do not repeat the fit or reload data. Results are central
# estimates; new-cutoff and background-fit uncertainties are not propagated.
# Independent theory is a separate comparison using the recorded parameters.

# %%
for part in parts:
    part.analyze_correlations(mu=MU_KHZ, background_start_us=BACKGROUND_START_US)
    print(f"W = {part.disorder_khz:g} kHz: backend analysis complete")
for scan in scans:
    scan._stack_parts()
    scan.data["couplings_mhz"] = np.array([part.data["couplings_mhz"] for part in scan.children])
    scan.data["recorded_kerr_mhz"] = np.array([
        part.data["recorded_kerr_mhz"] for part in scan.children])

point_options = [(f"K={1000 * float(part.data['recorded_kerr_mhz']):.3f}, "
                  f"W={part.disorder_khz:g} kHz", index) for index, part in enumerate(parts)]

# %%
def display_background_fit(point_index):
    """Show the fitted time interval and any invalid background components."""
    part = parts[point_index]
    data = part.data
    with plt.style.context(["default", {"font.size": 13}]):
        figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
        for axis, (first, second, label) in zip(axes, [(0, 0, "KK"), (0, 1, "KW"), (1, 1, "WW")]):
            axis.plot(data["time_us"], data["C_metric"][:, first, second], label="original")
            status = "subtraction disabled"
            if bool(data["C_metric_background_enabled"]):
                axis.axvspan(float(data["C_metric_background_start_us"]), data["time_us"][-1], color="0.93")
                axis.plot(data["time_us"], data["C_metric_background"][:, first, second], "k--", label="applied background")
                axis.plot(data["time_us"], data["C_metric_background_subtracted"][:, first, second], label="background subtracted")
                status = "valid fit" if data["C_metric_background_fit_valid"][first, second] else "invalid fit; original retained"
            axis.set(xlabel="Time (us)", ylabel=rf"$C_{{{label}}}(t)$", title=f"{label}: {status}")
        axes[0].legend(fontsize=8)
        figure.suptitle(f"Background fit: W={part.disorder_khz:g} kHz")
        plt.show()

display(widgets.interactive(display_background_fit,
                            point_index=widgets.Dropdown(options=point_options, description="Point")))

# %%
# Optional: save a new combined YAML/HDF5 pair, referring to original per-W files.
# Original per-W files are never overwritten. Existing output names are protected.
if SAVE_ASSEMBLED_DATA:
    for series_index, scan in enumerate(scans, start=1):
        print(scan.save(f"{ASSEMBLED_NAME}_series{series_index}",
                        directory=BASE_DIR / "assembled_data"))

# %% [markdown]
# ## 1. AGP versus disorder
#
# Select mu below. Original and background-subtracted points use the same kernel. Gray crosses
# show independent same-window theory; black dashes show infinite-time theory.
# No new-mu error bars are inferred from the saved errors.

# %%
def display_agp(mu_khz):
    """Show the measured KK, KW and WW components for every scan series."""
    cutoff_index = MU_KHZ.index(mu_khz)
    for scan in scans:
        data = scan.data
        scale = (1000 * data["coupling_mhz"])**2
        kerr_khz = 1000 * float(data["recorded_kerr_mhz"][0])
        with plt.style.context(["default", {"font.size": 14}]):
            figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
            for axis, (first, second, label) in zip(axes, [(0, 0, "KK"), (0, 1, "KW"), (1, 1, "WW")]):
                axis.plot(data["disorder_khz"], scale * data["agp_metric_theory_window"][
                    :, cutoff_index, first, second], "x:", color="gray", label="closed system, same window")
                axis.plot(data["disorder_khz"], scale * data["agp_metric_theory"][
                    :, cutoff_index, first, second], "k--", label="closed system, infinite time")
                axis.plot(data["disorder_khz"], data["agp_metric_scaled"][
                    :, cutoff_index, first, second], "o-", label="measured, original")
                if np.any(data["C_metric_background_enabled"]):
                    axis.plot(data["disorder_khz"], data["agp_metric_background_subtracted_scaled"][
                        :, cutoff_index, first, second], "s-", label="background subtracted")
                axis.set(xlabel="Disorder RMS W (kHz)", ylabel=rf"$g^2G_{{{label}}}$")
            axes[0].legend(fontsize=8)
            figure.suptitle(rf"$K={kerr_khz:.3f}$ kHz, $\mu={mu_khz:g}$ kHz")
            plt.show()


display(widgets.interactive(display_agp, mu_khz=widgets.SelectionSlider(
    options=MU_KHZ, value=MU_KHZ[-1], description="mu (kHz)")))


# %% [markdown]
# ## 2. Spectral function
#
# These are one-sided cosine transforms of the same measured C_metric(t),
# showing KK, KW and WW. The chosen window is explicit; DC and signed cross
# weights are retained. The dotted filter has unit peak and changes with mu.
# The second curve transforms the background-subtracted correlation; no FFT bin is zeroed.
# Selecting a point or mu does not reload any file or repeat the theory calculation.

# %%
def display_spectrum(point_index, mu_khz):
    """Transform the measured K/W correlator of one completed W point."""
    part = parts[point_index]
    data = part.data
    frequencies = spectrum_frequencies_khz(data["time_us"])
    frequencies = frequencies[frequencies <= SPECTRUM_MAX_KHZ]
    transform = cosine_transform_weights(
        data["time_us"], frequencies / 1000, SPECTRUM_WINDOW) / 1000
    filter_shape = 4 * mu_khz**2 * frequencies**2 / (frequencies**2 + mu_khz**2)**2
    with plt.style.context(["default", {"font.size": 14}]):
        figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
        for axis, (first, second, label) in zip(axes, [(0, 0, "KK"), (0, 1, "KW"), (1, 1, "WW")]):
            spectrum = transform @ data["C_metric"][:, first, second]
            axis.plot(frequencies, spectrum, label="measured, original")
            if bool(data["C_metric_background_enabled"]):
                axis.plot(frequencies, transform @ data["C_metric_background_subtracted"][:, first, second],
                          label="background subtracted")
            filter_axis = axis.twinx()
            filter_axis.plot(frequencies, filter_shape, "k:", linewidth=1, label="normalized filter")
            filter_axis.set(ylim=(0, 1.05), yticks=[])
            axis.set(xlabel="f (kHz)", ylabel=rf"$S_{{{label}}}$ (1/kHz)")
        axes[0].legend(fontsize=8)
        figure.suptitle(rf"$K={1000 * float(data['recorded_kerr_mhz']):.3f}$ kHz, "
                       rf"$W={part.disorder_khz:g}$ kHz, $\mu={mu_khz:g}$ kHz; {SPECTRUM_WINDOW} window")
        plt.show()


display(widgets.interactive(
    display_spectrum, point_index=widgets.Dropdown(options=point_options, description="Point"),
    mu_khz=widgets.SelectionSlider(options=MU_KHZ, value=MU_KHZ[-1], description="mu (kHz)")))

# %% [markdown] jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# ### 2-1. Spectral functions in a loglog scale

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
from theory.qsim.agp_ensemble import ensemble_metric_prediction

SCAN_INDEX = 0  # Index in the notebook's existing scans list

points = scans[SCAN_INDEX].children
kerr_khz = 1000 * float(points[0].data["recorded_kerr_mhz"])
time_us = np.asarray(points[0].data["time_us"])

# Positive n/T bins through Nyquist. Exclude DC and use no Hann window.
frequency_khz = np.arange(1, (len(time_us) - 1) // 2 + 1) * 1000 / time_us[-1]
transform = cosine_transform_weights(time_us, frequency_khz / 1000, window="raw") / 1000


def spectrum_components(correlation):
    """Return KK, KW, WW and the two eigenvalues of the signed spectrum at each frequency."""
    kk, kw, ww = (transform @ correlation[:, [0, 0, 1], [0, 1, 1]]).T
    center = (kk + ww) / 2
    splitting = np.hypot((kk - ww) / 2, kw)
    return np.array([kk, kw, ww, center - splitting, center + splitting])


spectra = {}
for part in points:
    data = part.data
    w = float(part.disorder_khz)
    print(f"K = {kerr_khz:.2f} kHz, W = {w:g} kHz", flush=True)

    theory = data.get("C_metric_theory")
    if (theory is None or theory.shape != data["C_metric"].shape
            or not np.isclose(data.get("theory_kerr_mhz", np.nan),
                              data["recorded_kerr_mhz"], rtol=0, atol=1e-12)):
        theory = ensemble_metric_prediction(
            part.photon_sector_number, data["disorder_detunings_mhz"],
            data["couplings_mhz"], float(data["recorded_kerr_mhz"]),
            [0, *part.swap_stors], part.swap_stors, data["disorder_patterns"],
            time_us, data["agp_mu"][:1],  # Required by the API; C_metric_theory is independent of mu.
        )["C_metric_theory"]

    spectra[w] = {
        "Raw": spectrum_components(data["C_metric"]),
        "Theory": spectrum_components(theory),
    }
    if data.get("C_metric_background_enabled", False):
        spectra[w]["Background subtracted"] = spectrum_components(data["C_metric_background_subtracted"])

    # At W=0, equal couplings and zero-sum patterns give zero theoretical KW.
    if (w == 0 and np.ptp(data["couplings_mhz"]) == 0
            and np.allclose(np.sum(data["disorder_patterns"], axis=1), 0, rtol=0, atol=1e-13)):
        spectra[w]["Theory"][1] = np.nan  # Zero has no position on a log axis.

print(f"Ready to plot {len(spectra)} W points.")

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
TRACE = "Background subtracted"#"Background subtracted"   # "Raw" or "Background subtracted"
SHOW_THEORY = True                # Same color as experiment, dashed line
DISPLAY_MU = False                # Show a vertical dotted line at MARKER_MU_KHZ
MARKER_MU_KHZ = 30
ERROR_SHADE = True

W_TO_PLOT = [0, 20, 40, 60]                  # None = all W; examples: [55] or [55, 65]
OVERLAY_W = True                  # False = one figure per W
X_LIM = (None, None)                  # kHz; None = automatic
Y_LIM_KK = (0.5e-4, 2e-2) #None                      # Example: (1e-5, 1e-1)
Y_LIM_KW = (0.1e-4, 5e-2)
Y_LIM_WW = (0.1e-4, 5e-1)
Y_LIM_DICT = {"KK": Y_LIM_KK,
              "KW": Y_LIM_KW,
              "WW": Y_LIM_WW}
all_w = sorted(spectra)
selected_w = all_w if W_TO_PLOT is None else W_TO_PLOT
colors = dict(zip(all_w, plt.cm.turbo(np.linspace(0.05, 0.90, len(all_w)))))
sources = [(TRACE, "-"), ("Theory", "--")] if SHOW_THEORY else [(TRACE, "-")]
titles = ["KK", "KW", "WW"]#, r"$\lambda_{\min}[S(f)]$", r"$\lambda_{\max}[S(f)]$"]

fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), constrained_layout=True)
panels = [axes[0, 0], axes[0, 1], axes[0, 2]]
# panels = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 2]]
for channel, (ax, title) in enumerate(zip(panels, titles)):
    for w in selected_w:
        for source, style in sources:
            values = spectra[w][source][channel]
            ax.loglog(frequency_khz, np.abs(values), style, color=colors[w], lw=1.5,
                      nonpositive="mask", label=f"{w:g}" if source == TRACE else "_nolegend_",
                      # marker="v", markevery=np.flatnonzero(values < 0).tolist(),
                      fillstyle="none", markersize=4)
            # ax.axvline([5, 28])
            if source == "Background subtracted":
                part = next(
                    part for part in parts
                    if np.isclose(part.disorder_khz, w)
                    and np.isclose(1000 * float(part.data["recorded_kerr_mhz"]), kerr_khz)
                )
                data = part.data
                component = [(0, 0), (0, 1), (1, 1)][channel]
                covariance = data["C_metric_background_covariance"][component]

                if data["C_metric_background_fit_valid"][component] and np.isfinite(covariance).all():
                    time_us = data["time_us"]
                    amplitude = data["C_metric_background_amplitude"][component]
                    rate = data["C_metric_background_rate_per_us"][component]
                    decay = np.exp(-rate * time_us)
                    transform = cosine_transform_weights(
                        time_us, frequency_khz / 1000, SPECTRUM_WINDOW
                    ) / 1000

                    jacobian = transform @ np.column_stack(
                        (decay, -amplitude * time_us * decay)
                    )
                    variance = np.sum((jacobian @ covariance) * jacobian, axis=1)
                    error = np.sqrt(np.maximum(variance, 0.0))

                    magnitude = np.abs(values)
                    upper = magnitude + error
                    valid = (frequency_khz > 0) & np.isfinite(upper)

                    if ERROR_SHADE:
                        y_floor = Y_LIM_DICT[title][0]
                        ax.fill_between(
                            frequency_khz,
                            np.maximum(magnitude - error, y_floor),
                            np.maximum(upper, y_floor),
                            where=valid, color=colors[w], alpha=0.18, linewidth=0,
                        )
                    else:
                        two_sided = valid & (magnitude > error)
                        reaches_zero = valid & (magnitude <= error) & (upper > 0)
                        bar_style = dict(
                            fmt="none", ecolor=colors[w], alpha=0.5,
                            elinewidth=0.8, capsize=2,
                        )
                        ax.errorbar(
                            frequency_khz[two_sided], magnitude[two_sided],
                            yerr=error[two_sided], **bar_style,
                        )
                        ax.errorbar(
                            frequency_khz[reaches_zero], upper[reaches_zero],
                            yerr=0.25 * upper[reaches_zero], uplims=True, **bar_style,
                        )
        if X_LIM is not None:
            try:
                ax.set_xlim(X_LIM)
            except:
                pass
        if Y_LIM_DICT is not None:
            try:
                ax.set_ylim(Y_LIM_DICT[title])
            except:
                pass

    ax.set(title=title, xlabel="Frequency (kHz)", ylabel="Magnitude (1/kHz)")
    if DISPLAY_MU:
        ax.axvline(MARKER_MU_KHZ, color="0.4", ls=":", lw=1)

    axes[1, 1].axis("off")
    handles, labels = panels[0].get_legend_handles_labels()
    axes[1, 1].legend(handles, labels, title="W (kHz)", loc="center", ncol=2, frameon=False)

    caption = f"K = {kerr_khz:.2f} kHz   |   {TRACE} (solid)"
    if SHOW_THEORY:
        caption += "   |   Theory (dashed)"
    fig.suptitle(caption)
plt.show()


# %% [markdown]
# ## 3. AGP flow directions
#
# Segments follow the eigenvector of the smaller eigenvalue of the measured
# 2x2 K/W metric. Their length is only for display; each axis is unoriented.
# Color is the measured anisotropy lambda_max/lambda_min, on a linear 1--30 scale.
# Nonpositive minimum eigenvalues are retained and shown gray. Black dashed
# segments show independent theory at the same measured parameter points.
# Sparse points determine local directions, not continuous measured streamlines.
# Select original or background-subtracted metrics below. Invalid corrected fits
# have no measured direction; the original view remains available.

# %%
def display_flow(mu_khz, background_subtracted=False):
    """Compare local minimum-metric directions without interpolating measured paths."""
    cutoff_index = MU_KHZ.index(mu_khz)
    metric_key = "agp_metric_background_subtracted" if background_subtracted else "agp_metric"
    color_scale, color_map = plt.Normalize(1., 30., clip=True), plt.get_cmap("plasma_r")
    with plt.style.context(["default", {"font.size": 14}]):
        figure, (flow_axis, angle_axis) = plt.subplots(1, 2, figsize=(10, 6), constrained_layout=True)
        for series_index, scan in enumerate(scans, start=1):
            data = scan.data
            eigenvalues = data[metric_key + "_eigenvalues"][:, cutoff_index]
            eigenvectors = data[metric_key + "_eigenvectors"][:, cutoff_index]
            theory_vectors = data["agp_metric_theory_eigenvectors"][:, cutoff_index]
            directions, theory_directions = eigenvectors[:, :, 0], theory_vectors[:, :, 0]
            angles = (np.degrees(np.arctan2(directions[:, 1], directions[:, 0])) + 90) % 180 - 90
            theory_angles = (np.degrees(np.arctan2(
                theory_directions[:, 1], theory_directions[:, 0])) + 90) % 180 - 90
            anisotropy = np.full(len(eigenvalues), np.nan)
            np.divide(eigenvalues[:, 1], eigenvalues[:, 0], out=anisotropy, where=eigenvalues[:, 0] > 0)
            for point_index, strength in enumerate(data["disorder_khz"]):
                center = np.array([1000 * data["recorded_kerr_mhz"][point_index], strength])
                measured_segment = center + np.array([[-3.], [3.]]) * directions[point_index]
                theory_segment = center + np.array([[-4.5], [4.5]]) * theory_directions[point_index]
                color = color_map(color_scale(anisotropy[point_index])) if np.isfinite(anisotropy[point_index]) else "0.6"
                flow_axis.plot(theory_segment[:, 0], theory_segment[:, 1], "k--", linewidth=1.5)
                flow_axis.plot(measured_segment[:, 0], measured_segment[:, 1], color=color, linewidth=3)
                angle_axis.scatter(strength, angles[point_index], color=color, edgecolor="0.25", zorder=3)
            theory_angles[1:][np.abs(np.diff(theory_angles)) > 90] = np.nan
            kerr_khz = 1000 * float(data["recorded_kerr_mhz"][0])
            angle_axis.plot(data["disorder_khz"], theory_angles, "k--",
                            label=f"theory: K={kerr_khz:.3f} kHz, series {series_index}")
        flow_axis.set(xlabel="Kerr K (kHz)", ylabel="Disorder RMS W (kHz)")
        flow_axis.set_aspect("equal", adjustable="datalim")
        angle_axis.set(xlabel="Disorder RMS W (kHz)", ylabel="Minimum-direction angle (deg)", ylim=(-90, 90))
        angle_axis.legend(fontsize=8)
        colorbar = figure.colorbar(plt.cm.ScalarMappable(norm=color_scale, cmap=color_map),
                                   ax=[flow_axis, angle_axis], ticks=[1, 5, 10, 20, 30])
        colorbar.ax.set_yticklabels(["1", "5", "10", "20", ">=30"])
        colorbar.set_label(r"Anisotropy $\lambda_{\max}/\lambda_{\min}$")
        kind = "background subtracted" if background_subtracted else "original"
        figure.suptitle(rf"$\mu={mu_khz:g}$ kHz; {kind}; central estimates")
        plt.show()


display(widgets.interactive(
    display_flow, mu_khz=widgets.SelectionSlider(options=MU_KHZ, value=MU_KHZ[-1], description="mu (kHz)"),
    background_subtracted=widgets.Checkbox(value=any(bool(part.data["C_metric_background_enabled"]) for part in parts),
                                           disabled=not any(bool(part.data["C_metric_background_enabled"]) for part in parts),
                                           description="Subtract background")))

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
