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
