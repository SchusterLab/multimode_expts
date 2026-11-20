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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Figures and checks for the spectral-function tutorial
#
# The vault note `guan/AGP/2026-11-19 tutorial - spectral function of the central boson.md` uses the figures
# (written to `figures/spectral_tutorial/`) and quotes the checks E1 to E5. Model and probes as in
# `spectral_function.py`: 1 hub and 4 storage modes, 3 photons ($D = 35$), $g = 20$ kHz, Gaussian patterns
# (mean removed, RMS $W$), probes hub Kerr $n_0(n_0-1)/2$, hub number $n_0$, storage number $n_s$ (mean over the
# 4 equivalent modes) and $V = \partial H/\partial W = -\sum_s \epsilon_s n_s$.

# %%
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from theory.qsim.agp import probe_values
from theory.qsim.central_boson import disorder_pattern, disorder_values
from theory.qsim.spectral_ensemble import (DEFAULT_PROBES, StarSetup, ensemble_spectra, positive_totals, stick_spectrum,
                                           zero_disorder_lines)

SETUP = StarSetup(photon_number=3, storage_modes=4, coupling_mhz=0.02)
G = SETUP.coupling_mhz
K0, W0 = -0.027, 0.035                    # MHz: the generic point where the two paths cross
EDGES = np.geomspace(1e-6, 5, 90)         # MHz
CENTERS = np.sqrt(EDGES[:-1] * EDGES[1:])
SAMPLES = 3000
FIGURES = Path("figures/spectral_tutorial")
FIGURES.mkdir(parents=True, exist_ok=True)
# ordinal blue ramp (light to dark), one colour per point along a path
RAMP = ["#86b6ef", "#5598e7", "#3987e5", "#256abf", "#1c5cab", "#104281", "#0d366b"]
TITLES = {"hub Kerr": r"hub Kerr $n_0(n_0-1)/2$", "hub number": r"hub number $n_0$",
          "storage number": r"storage number $n_s$", "disorder V": r"disorder $V = -\sum_s \epsilon_s n_s$"}


def ramp(count):
    return [RAMP[round(i)] for i in np.linspace(0, len(RAMP) - 1, count)]


def mark(ax, x, label, dx=0):
    """A numbered pointer at the top of the panel."""
    ax.annotate(label, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(dx, 9), textcoords="offset points",
                ha="center", va="center", fontsize=8, bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="0.3"),
                arrowprops=dict(arrowstyle="-", color="0.3", lw=0.8))


def path_row(points, labels, w0_lines=None, pointers=(), depth=1e-7, verticals=None, filename=None, title=""):
    """One row, one panel per probe; each point of the path is one curve (ensemble density, weight / MHz).

    ``w0_lines``: K for the exact W = 0 lines, drawn as gray ticks at the bottom (positions only).
    ``verticals``: per point, a frequency to mark with a dashed line in that point's colour.
    """
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9), sharex=True)
    colors = ramp(len(points))
    results = [ensemble_spectra(SETUP, k, w, SAMPLES, EDGES, seed=i) for i, (k, w) in enumerate(points)]
    lines = zero_disorder_lines(SETUP, w0_lines) if w0_lines is not None else None
    for ax, name in zip(axes, DEFAULT_PROBES):
        top = max(r[name]["density"].max() for r in results)
        for r, color, label in zip(results, colors, labels):
            d = r[name]["density"]
            ax.stairs(np.where(d > 0, d, np.nan), EDGES, color=color, lw=1.6, label=label)
        if verticals is not None:
            for x, color in zip(verticals, colors):
                ax.axvline(x, color=color, ls="--", lw=0.8)
        if lines is not None:
            s = lines[name]
            strong = s["f"][s["w"] > 1e-3 * s["w"].max()]
            ax.vlines(strong, top * depth, top * depth * 30, color="0.45", lw=1.2,
                      label="W = 0 lines (position)" if name == "hub Kerr" else None)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(top * depth, top * 5)
        ax.set_title(TITLES[name], fontsize=9, pad=16)
        ax.set_xlabel(r"frequency $E_i - E_j$ (MHz)")
        ax.grid(alpha=0.2, lw=0.5)
        for i, (x, number) in enumerate(pointers):
            mark(ax, x, number, dx=(-7 if i % 2 == 0 else 7) if len(pointers) > 1 else 0)
    axes[0].set_ylabel("weight / MHz")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    if filename:
        fig.savefig(FIGURES / filename, dpi=150, bbox_inches="tight")
    return results


# %% [markdown]
# ## Figure A. Path A: $W$ from 1 kHz to 1 MHz at $K = -27$ kHz
#
# Pointers: 1 at $2g = 40$ kHz, 2 at $4g = 80$ kHz (W = 0 lines).

# %%
PATH_A = [0.001, 0.01, 0.035, 0.1, 0.3, 1.0]
path_row([(K0, w) for w in PATH_A], [f"W = {w * 1e3:g} kHz" for w in PATH_A], w0_lines=K0,
         pointers=[(2 * G, "1"), (4 * G, "2")], filename="path_A_disorder.png",
         title=f"Path A: disorder W from 1 kHz to 1 MHz at K = {K0 * 1e3:g} kHz")

# %% [markdown]
# ## Figure B. Path B: $|K|$ from 0 to 1 MHz at $W = 35$ kHz
#
# Pointers: 3 at 0.11 MHz; 4 and 5 at $|K|$ and $2|K|$ for $K = -1$ MHz (the hub Kerr lines at large $|K|$, E5).

# %%
PATH_B = [0.0, -0.003, -0.01, -0.027, -0.1, -0.3, -1.0]
path_row([(k, W0) for k in PATH_B], [f"K = {k * 1e3:g} kHz" for k in PATH_B],
         pointers=[(0.114, "3"), (1.0, "4"), (2.0, "5")], filename="path_B_kerr.png",
         title=f"Path B: Kerr K from 0 to -1 MHz at W = {W0 * 1e3:g} kHz")

# %% [markdown]
# ## Figure C. Close to the line $W = 0$: $W$ from 0.1 to 3 kHz at $K = -27$ kHz
#
# Below the lowest $W = 0$ line (10.7 kHz): dashed lines mark $f = W$ for each curve. Pointer 6: the
# sub-line cluster (E4).

# %%
PATH_C = [0.0001, 0.0003, 0.001, 0.003]
path_row([(K0, w) for w in PATH_C], [f"W = {w * 1e3:g} kHz" for w in PATH_C], w0_lines=K0, depth=1e-16,
         verticals=PATH_C, pointers=[(3e-4, "6")], filename="path_C_near_W0.png",
         title=f"Close to W = 0: W from 0.1 to 3 kHz at K = {K0 * 1e3:g} kHz")

# %% [markdown]
# ## E1. The free line $K = 0$: where the sticks are
#
# At $K = 0$ the many-body levels are sums of single-particle levels $e_k$ (the photon-number-1 sector). The number
# probes and $V$ are one-body operators, so their sticks must lie on $e_k - e_l$; hub Kerr is a two-body operator
# ($\tfrac12 a_0^{\dagger 2} a_0^2$), so its sticks must lie on $e_k + e_l - e_m - e_n$. 50 patterns at $W = 35$ kHz.

# %%
rng = np.random.default_rng(3)
worst_two, worst_one, kerr_count, kerr_not_one_body = 0.0, 0.0, 0, 0
for _ in range(50):
    unit = disorder_pattern(rng, 4, 1.0)
    e = np.linalg.eigvalsh(StarSetup(photon_number=1).model(W0 * unit, 0.0).hamiltonian_MHz)
    two = np.array(sorted({abs(a + b - c - d) for a, b, c, d in itertools.product(e, repeat=4)}))
    one = np.array(sorted({abs(a - b) for a, b in itertools.product(e, repeat=2)}))
    model = SETUP.model(W0 * unit, 0.0)
    f, w, _ = stick_spectrum(model, probe_values(model.fock_basis, 0, "kerr"))
    f = f[w > 1e-10 * w.max()]
    worst_two = max(worst_two, np.abs(f[:, None] - two[None]).min(1).max())
    kerr_count += len(f)
    kerr_not_one_body += int(np.sum(np.abs(f[:, None] - one[None]).min(1) > 1e-6))
    for values in (probe_values(model.fock_basis, 0, "number"), probe_values(model.fock_basis, 1, "number"),
                   disorder_values(model.fock_basis, unit)):
        f, w, _ = stick_spectrum(model, values)
        f = f[w > 1e-10 * w.max()]
        worst_one = max(worst_one, np.abs(f[:, None] - one[None]).min(1).max())
print(f"E1. K = 0: hub Kerr sticks are off the nearest e_k + e_l - e_m - e_n by at most {worst_two:.1e} MHz; "
      f"{kerr_not_one_body} of {kerr_count} are on no e_k - e_l. n_0, n_1 and V sticks are off the nearest e_k - e_l by "
      f"at most {worst_one:.1e} MHz")
assert worst_two < 1e-12 and worst_one < 1e-12

# %% [markdown]
# ## E2. Large $|K|$ and large $W$: totals against first-order perturbation theory
#
# With $T$ the hopping part of $H$ (independent of $K$, $W$ and the pattern), the first-order prediction for the
# positive-frequency total is
# hub Kerr: $\frac{1}{2DK^2}\sum_{a,c:\,N_K(a)\neq N_K(c)} T_{ca}^2$ ($N_K = n_0(n_0-1)/2$ of the Fock state);
# $V$: $\frac{1}{2DW^2}\sum_{a,c} T_{ca}^2$.

# %%
bare = SETUP.model(np.zeros(4), 0.0)
T = bare.hamiltonian_MHz.copy()
np.fill_diagonal(T, 0.0)
D = len(T)
NK = probe_values(bare.fock_basis, 0, "kerr")
KERR_PT = np.sum(T**2 * (NK[:, None] != NK[None, :])) / (2 * D)
V_PT = np.sum(T**2) / (2 * D)
E2_K = [-0.1, -0.3, -1.0, -3.0]
E2_W = [0.1, 0.3, 1.0, 3.0]
e2_k = [positive_totals(SETUP, k, W0, 400, seed=1) for k in E2_K]
e2_w = [positive_totals(SETUP, K0, w, 1000, seed=2) for w in E2_W]
for k, r in zip(E2_K, e2_k):
    print(f"E2. K = {k:5} MHz: hub Kerr total x K^2 / prediction = {r['hub Kerr'][0] * k**2 / KERR_PT:.4f} "
          f"+- {r['hub Kerr'][1] * k**2 / KERR_PT:.4f}")
for w, r in zip(E2_W, e2_w):
    print(f"E2. W = {w:4} MHz: V total x W^2 / prediction = {r['disorder V'][0] * w**2 / V_PT:.4f} "
          f"+- {r['disorder V'][1] * w**2 / V_PT:.4f}; storage n_s total x W = {r['storage number'][0] * w:.2e} "
          f"+- {r['storage number'][1] * w:.1e}; hub n_0 total x W = {r['hub number'][0] * w:.2e} +- {r['hub number'][1] * w:.1e}")

# %% [markdown]
# ## E3. Large $W$: which patterns carry the single-mode and hub weight
#
# The fraction of patterns with storage mode 1 within $5g$ of the hub ($|W\epsilon_1| < 5g$), and the share of the
# $n_1$ weight they carry; for the hub, patterns with any storage mode within $5g$. A pattern is uniform on a sphere
# of radius 2 in the 3-dimensional zero-mean plane, so (Archimedes) $\epsilon_1$ is uniform on $[-\sqrt3, \sqrt3]$ and the
# expected fraction is $5g/(\sqrt3\,W)$.

# %%
for w in (0.5, 1.0, 2.0):
    rng = np.random.default_rng(4)
    n1, n0, near1, near_any = [], [], [], []
    for _ in range(3000):
        unit = disorder_pattern(rng, 4, 1.0)
        model = SETUP.model(w * unit, K0)
        n1.append(stick_spectrum(model, probe_values(model.fock_basis, 1, "number"))[1].sum())
        n0.append(stick_spectrum(model, probe_values(model.fock_basis, 0, "number"))[1].sum())
        near1.append(abs(w * unit[0]) < 5 * G)
        near_any.append(np.min(np.abs(w * unit)) < 5 * G)
    n1, n0, near1, near_any = map(np.array, (n1, n0, near1, near_any))
    print(f"E3. W = {w} MHz: |W e_1| < 5g in {near1.mean():.3f} of patterns (expected {5 * G / (np.sqrt(3) * w):.3f}), carrying {n1[near1].sum() / n1.sum():.2f} of the "
          f"n_1 weight; some |W e_s| < 5g in {near_any.mean():.3f}, carrying {n0[near_any].sum() / n0.sum():.2f} of the n_0 weight")

# %% [markdown]
# ## E4. Close to $W = 0$: the weight below the lowest $W = 0$ line, against $W$
#
# Weight of the sticks below 5 kHz (the lowest $W = 0$ line is at 10.7 kHz), mean over 1000 patterns, and its
# weighted mean frequency over $W$.

# %%
E4_W = np.array([3e-5, 1e-4, 3e-4, 1e-3])
LOW = 0.005
lowest = {name: s["f"].min() for name, s in zero_disorder_lines(SETUP, K0).items()}
print("E4. lowest W = 0 line (kHz):", {name: round(f * 1e3, 2) for name, f in lowest.items()})
e4 = {name: np.zeros((len(E4_W), 2)) for name in ("hub Kerr", "hub number", "storage n_1", "disorder V")}
for i, w in enumerate(E4_W):
    rng = np.random.default_rng(0)
    for _ in range(1000):
        unit = disorder_pattern(rng, 4, 1.0)
        model = SETUP.model(w * unit, K0)
        for name, values in (("hub Kerr", probe_values(model.fock_basis, 0, "kerr")),
                             ("hub number", probe_values(model.fock_basis, 0, "number")),
                             ("storage n_1", probe_values(model.fock_basis, 1, "number")),
                             ("disorder V", disorder_values(model.fock_basis, unit))):
            f, wt, _ = stick_spectrum(model, values)
            low = f < LOW
            e4[name][i] += (wt[low].sum() / 1000, (f[low] * wt[low]).sum() / 1000)
for name, acc in e4.items():
    slope = np.polyfit(np.log(E4_W), np.log(acc[:, 0]), 1)[0]
    print(f"E4. {name:12s}: weight below 5 kHz {np.array2string(acc[:, 0], precision=2)}, slope in W {slope:.3f}; "
          f"mean frequency / W {np.array2string(acc[:, 1] / acc[:, 0] / E4_W, precision=3)}")

# %% [markdown]
# ## E5. Large $|K|$: where the hub Kerr weight sits
#
# Share of the hub Kerr weight within $|K| \pm 0.2$ MHz and $2|K| \pm 0.2$ MHz at $K = -1$ and $-3$ MHz ($W = 35$ kHz).
# First order: hops between $n_0 = 1$ and $2$ change $N_K$ by 1 (line at $|K|$), hops between $n_0 = 2$ and $3$ by 2 (line at
# $2|K|$), each with amplitude $T_{ca}/K$; hops between $n_0 = 0$ and $1$ do not change $N_K$.

# %%
N0 = np.array([s[0] for s in bare.fock_basis])
pair_n0 = np.minimum(N0[:, None], N0[None, :])
share_k = np.sum(T**2 * (pair_n0 == 1) * (np.abs(N0[:, None] - N0[None, :]) == 1)) / np.sum(T**2 * (NK[:, None] != NK[None, :]))
print(f"E5. first-order shares: at |K| {share_k:.3f}, at 2|K| {1 - share_k:.3f}")
for k in (-1.0, -3.0):
    rng = np.random.default_rng(5)
    f_all, w_all = [], []
    for _ in range(300):
        model = SETUP.model(W0 * disorder_pattern(rng, 4, 1.0), k)
        f, wt, _ = stick_spectrum(model, probe_values(model.fock_basis, 0, "kerr"))
        f_all.append(f)
        w_all.append(wt)
    f, wt = np.concatenate(f_all), np.concatenate(w_all)
    at_k, at_2k = np.abs(f - abs(k)) < 0.2, np.abs(f - 2 * abs(k)) < 0.2
    print(f"E5. K = {k} MHz: hub Kerr weight share at |K|: {wt[at_k].sum() / wt.sum():.3f}, at 2|K|: "
          f"{wt[at_2k].sum() / wt.sum():.3f}, elsewhere {1 - (wt[at_k].sum() + wt[at_2k].sum()) / wt.sum():.1e}")

# %% [markdown]
# ## Figure D. The scaling laws of E2 and E4

# %%
fig, axes = plt.subplots(1, 4, figsize=(19, 3.9))
ax = axes[0]
y = np.array([r["hub Kerr"][0] for r in e2_k]) * np.array(E2_K)**2 / KERR_PT
ax.semilogx(np.abs(E2_K), y, "o-", color=RAMP[3], ms=6, label=r"hub Kerr total $\times K^2$ / prediction")
ax.axhline(1, color="0.4", ls=":", lw=1)
ax.set_xlabel("|K| (MHz)")
ax.set_ylabel("ratio")
ax.set_title(f"large |K| (W = {W0 * 1e3:g} kHz)", fontsize=9)
ax.set_ylim(0.9, 1.05)
ax.legend(fontsize=7)
ax = axes[1]
y = np.array([r["disorder V"][0] for r in e2_w]) * np.array(E2_W)**2 / V_PT
e = np.array([r["disorder V"][1] for r in e2_w]) * np.array(E2_W)**2 / V_PT
ax.errorbar(E2_W, y, e, fmt="o-", color=RAMP[5], ms=6, label=r"V total $\times W^2$ / prediction")
ax.axhline(1, color="0.4", ls=":", lw=1)
ax.set_xscale("log")
ax.set_ylim(0.8, 1.05)
ax.set_xlabel("W (MHz)")
ax.set_ylabel("ratio")
ax.set_title(f"large W (K = {K0 * 1e3:g} kHz)", fontsize=9)
ax.legend(fontsize=7)
ax = axes[2]
for name, color in (("storage number", RAMP[1]), ("hub number", RAMP[4])):
    y = np.array([r[name][0] for r in e2_w]) * np.array(E2_W)
    e = np.array([r[name][1] for r in e2_w]) * np.array(E2_W)
    ax.errorbar(E2_W, y, e, fmt="o-", color=color, ms=6, label=rf"{name} total $\times W$")
ax.set_xscale("log")
ax.set_ylim(0, None)
ax.set_xlabel("W (MHz)")
ax.set_ylabel("total x W (MHz)")
ax.set_title(f"large W (K = {K0 * 1e3:g} kHz)", fontsize=9)
ax.legend(fontsize=7)
ax = axes[3]
for (name, acc), color, power in zip(e4.items(), (RAMP[3], RAMP[2], RAMP[1], RAMP[5]), (4, 4, 0, 2)):
    ax.loglog(E4_W * 1e3, acc[:, 0], "o-", color=color, ms=6, label=f"{name} (slope {power})")
ax.set_xlabel("W (kHz)")
ax.set_ylabel("weight below 5 kHz")
ax.set_title(f"close to W = 0 (K = {K0 * 1e3:g} kHz)", fontsize=9)
ax.legend(fontsize=7)
for ax in axes:
    ax.grid(alpha=0.2, lw=0.5)
fig.tight_layout()
fig.savefig(FIGURES / "scaling_laws.png", dpi=150, bbox_inches="tight")
