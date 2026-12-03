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
#     display_name: pixi-cwd
#     language: python
#     name: pixi-cwd
# ---

# %% [markdown]
# # The heralded sequential AGP ensembles: what the saved data holds
#
# Three data sets of jonginn (11-16..21): N = 3, 500 disorder patterns, heralded, five
# directions each. Pick a data set in the vault table (`Lab/datasets/AGP.md`, view
# "AGP current"), copy its file name (the key), and load it with that key only.
#
# `vault_datasets.load(key)` reads the note, finds the manifest on this machine, and
# loads the assembled HDF5 with the class that saved it. That gives the top-level
# arrays (`data`) and the HDF5 attributes (`attrs`), not the job files.

# %%
import pandas as pd

from experiments import vault_datasets
from experiments.assembled_data import contents

KEYS = dict(
    k3="agp_flow_at_Kerr_3KHz_20261118_series1",          # 0.45 mA, Kerr 3 kHz, W 0-120
    k28="agp_flow_at_Kerr_28KHz_20261120_series1",        # 0.25 mA, Kerr 28 kHz, W 0-120
    k28_long="agp_flow_at_Kerr_28KHz_20261121_longer_series1",  # 0.25 mA, 2x the cycles, W 0-60
)

# %% [markdown]
# ## 1. The notes: what the vault says about each data set

# %%
COLUMNS = ["status", "class", "bias_mA", "kerr_khz", "N", "directions", "W_khz",
           "cycles_max", "patterns", "herald", "g_khz", "jobs", "dates"]
notes = pd.DataFrame({name: vault_datasets.dataset(key) for name, key in KEYS.items()}).T
notes[COLUMNS]

# %% [markdown]
# ## 2. Load the top-level data

# %%
scans = {name: vault_datasets.load(key) for name, key in KEYS.items()}
{name: type(scan).__name__ for name, scan in scans.items()}

# %% [markdown]
# ## 3. What is in `data`: the shape of each array, side by side
#
# The axes: W (disorder strengths), direction (5), cycle, cutoff mu (7), pattern (500),
# storage mode (4), metric axes (2 x 2) and local axes (5 x 5).

# %%
shapes = pd.concat({name: contents(scan.data).set_index("key")["shape"]
                    for name, scan in scans.items()}, axis=1)
shapes

# %% [markdown]
# The small arrays (the values of the axes):

# %%
small = contents(scans["k28_long"].data).dropna(subset=["value"])
small[["key", "shape", "value"]]

# %% [markdown]
# ## 4. The attributes: the code and the settings of the saved analysis

# %%
pd.DataFrame({name: {key: value for key, value in scan.attrs.items() if key != "analysis"}
              for name, scan in scans.items()}).T

# %%
pd.DataFrame({name: scan.attrs.get("analysis", {}) for name, scan in scans.items()})

# %% [markdown]
# ## 5. Time traces against the closed-system theory
#
# The top-level files have no theory traces: they come from a re-integration of the saved
# correlations, which drops them. Each W file has `C1_theory` (from its original analysis,
# at the recorded Kerr), so read that one array from each W file in the scan manifest
# (about 2 s per file over SMB). The check: the W file has the same `C1_corrected` as the scan.

# %%
import h5py
import numpy as np
from pathlib import Path

from experiments.assembled_data import read_manifest

for name, scan in scans.items():
    theory, largest = {}, 0.
    for index, path in enumerate(read_manifest(scan.manifest_path)["raw_files"]):
        with h5py.File(Path(path).with_suffix(".h5"), "r") as handle:
            theory[float(handle["disorder_khz"][()])] = handle["C1_theory"][()]
            largest = max(largest, np.nanmax(np.abs(handle["C1_corrected"][()]
                                                     - scan.data["C1_corrected"][index])))
    scan.data["C1_theory"] = np.stack([theory[float(w)] for w in scan.data["disorder_khz"]])
    print(f"{name}: {len(theory)} W files, max |C1 (W file) - C1 (scan)| = {largest:.1e}")

# %%
for name, scan in scans.items():
    figure, axes = scan.display_correlation()
    figure.suptitle(f"{name}: C1(t), corrected (blue), closed system (dashed)")

# %% [markdown]
# Measured over theory: at t = 0 (mean over W), and over the last 20 points (W x direction).

# %%
for name, scan in scans.items():
    measured, closed = scan.data["C1_corrected"], scan.data["C1_theory"]
    print(name, "window", round(float(scan.data["time_us"][-1])), "us")
    print("  t = 0:", np.round((measured[:, :, 0] / closed[:, :, 0]).mean(0), 3))
    print("  late:\n", np.round(measured[:, :, -20:].mean(-1) / closed[:, :, -20:].mean(-1), 2))

# %% [markdown]
# ## 6. Spectra on log-log axes, no DC removal
#
# |S(f)|, the cosine transform of C1 (Hann window), measured and closed system over the same
# window; dotted line at 2/T. Above about 20 kHz the measured spectrum follows the theory.
# Below that, the slow decay A exp(-t/tau) of the DC part adds a Lorentzian tail,
# about 4A / (tau (2 pi f)^2): about 1.5e-3 per kHz at 7 kHz for A = 0.6, tau = 0.8 ms. It
# fills in the dips of the theory at the level-spacing scale (8-15 kHz).

# %%
for name, scan in scans.items():
    figure, axes = scan.display_spectrum(directions=[0, 4, 7] if name != "k3" else [0, 1, 5],
                                         mu=[], max_khz=200, log=True)
    figure.suptitle(f"{name}: |S(f)|, no DC removal")

# %% [markdown]
# ## 7. Spectra with the DC part removed
#
# `subtract_dc(start_us)`: measured C1 minus a fit A exp(-rate t) for t >= start_us (the start
# of the saved analysis of each scan: 30 us for k3, 10 us for k28 and k28_long); theory C1 minus
# its infinite-time average over the 500 patterns. Then the same log-log display.

# %%
for name, scan in scans.items():
    scan.subtract_dc(start_us=scan.attrs["analysis"]["background_start_us"])
    figure, axes = scan.display_spectrum(directions=[0, 4, 7] if name != "k3" else [0, 1, 5],
                                         mu=[], max_khz=200, log=True, connected=True)
    figure.suptitle(f"{name}: |S(f)|, DC removed")

# %% [markdown]
# The fitted lifetimes 1 / rate (us), W x direction:

# %%
{name: np.round(1 / scan.data["C1_background_rate_per_us"]) for name, scan in scans.items()}
