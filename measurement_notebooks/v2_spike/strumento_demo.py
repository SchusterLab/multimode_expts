# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3 (v2)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # tProc V2 + Strumento: what a measurement session looks like
#
# Prototype on branch `v2` (`docs/v2/strumento-spike-report.md`). Run in the v2 env:
# `pixi run -e v2 jupyter lab` (or run this file with `pixi run -e v2 python`).
# Everything here runs offline: real V2 assembly, toy shots (`ToySoc`). On the board, replace
# `soc` by the Pyro proxy of the board with V2 firmware loaded; nothing else changes.

# %%
import warnings

warnings.simplefilter("ignore", SyntaxWarning)  # qick 0.2.418 parser regexes

from multimode import build_device, load_v1_version
from multimode.experiments.floquet_train import FloquetTrain
from multimode.experiments.hold_populations import HoldPopulations
from multimode.experiments.multiparity_confusion import MultiParityConfusion
from multimode.experiments.sideband_rabi import SidebandLengthRabi
from multimode.experiments.swap_error_amp import SwapErrorAmp
from multimode.toy import ToySoc

# %% [markdown]
# ## The device
# The V1 config versions are converted once into the typed model: scalars, units in the names,
# one place for each quantity, unknown keys refused. `source` says what was not converted.

# %%
model = load_v1_version("CFG-HW-20261030-00009", "CFG-M1-20261030-00003", "CFG-FL-20261029-00021")
dev = build_device(model)
soc = ToySoc(dev.soccfg_snapshot)
model.source["not_converted"]

# %% [markdown]
# Gates read the live calibration. No channel numbers, no pulse arrays:

# %%
dev.ladder.f_state(2)            # |g,0> -> |f,2>: g0-e0, e0-f0, f0-g1, g1-e1, e1-f1, f1-g2, g2-e2, e2-f2
dev.swap("M1-S4", "hpi", phase=90)
dev.reset.full(man=True, herald=True)

# %% [markdown]
# ## f2-g3 length Rabi (jonginn's multiphoton calibration step)
# One line. The defaults (|f,2> prep, map back with e2-f2) are part of the experiment, not of
# a defaults dict in the notebook. The length sweep is a tProc loop: one program.

# %%
out = SidebandLengthRabi(dev, photon=2, stop_us=1.2, points=61, reps=300).run(soc, plot=True)
out

# %% [markdown]
# The update is a proposal. Accept it, and the model records where the value came from:

# %%
model = model.apply(out.updates)
dev = build_device(model)
model.provenance

# %% [markdown]
# Params are a contract: a typo fails here, and `help()` / the LSP list every field.

# %%
try:
    SidebandLengthRabi(dev, photon=2, stopp_us=1.2)
except ValueError as e:
    print(e)
SidebandLengthRabi.Params.model_json_schema()["properties"].keys()

# %% [markdown]
# ## M1-S4 swap gain, error amplification (seb's autocal step)
# Rows of 2N swaps are a host axis; the gain is a tProc loop; the 2N swaps are a hardware repeat.

# %%
out = SwapErrorAmp(dev, swap="M1-S4", reps=400, reset={"herald": True}).run(soc, plot=True)
out

# %% [markdown]
# ## Decay of |f,n> during a hold (guan's histogram-as-sweep study)
# References and test preparations in one experiment; every shot kept and classified g/e/f.

# %%
out = HoldPopulations(dev, holds_us=[0, 2, 5, 10, 20, 40], reps=800).run(soc, plot=True)
{k: round(v, 2) for k, v in out.fit.derived.items() if k.startswith("tau")}

# %% [markdown]
# ## Multiparity confusion matrix (two reads, on-board branch)

# %%
out = MultiParityConfusion(dev, reps=1500).run(soc, plot=True)
out

# %% [markdown]
# ## Floquet train, 800 cycles in one hardware loop
# Needs the named-repeat sweep (Strumento branch `feat/named-repeat-sweeps`).

# %%
out = FloquetTrain(dev, modes=[4, 5, 6, 7], cycles=[1, 10, 50, 100, 200, 400, 800], reps=200).run(soc, plot=True)
[len(p.binprog["pmem"]) for p in out.result.meta["programs"]]  # instructions per program

# %% [markdown]
# Any preparation is a `Seq`, so the class name says what is measured, not a pulse list:

# %%
prep = dev.ladder.fock(1).play(dev.ladder.ge(1))  # |e,1>; Strumento has no Seq + Pulse
SwapErrorAmp(dev, prep=prep, swap="M1-S1", pairs=[1, 2], points=11, reps=100).run(soc, save=False)
