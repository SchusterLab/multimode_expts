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
# # The $W = 0$ line: photon number and pattern averaging
#
# Follow-up of `w0_line_paper_protocol.py` (8 photons, 3 fixed patterns). Same protocol and the same
# definitions: preserving direction $K$, breaking direction $W$ along a unit-RMS pattern $\epsilon$; the central 50%
# of the eigenstates; exactly degenerate pairs dropped; $\omega_H$ the median non-zero spacing of the central states at
# $W = 0$; $\mu = c\,\omega_H$. Three questions:
#
# - **S1.** Fixed patterns at 3, 8 and 10 photons: does the switch of $n_\mathrm{min}$ at $W/\mu \sim 1$ survive at 3 photons
#   (the experimental case), and do the exponents ($\chi_K - \chi_K(0) \propto W^2$, $\chi_V \propto 1/\mu$) get closer to
#   the paper at 10?
# - **S2.** Pattern averaging (no $K$ jitter) at 3 and 8 photons: does the switch survive the average over patterns?
# - **S3.** The collapse of $\Phi_K$ against $\omega/W$ at 3 and 10 photons, and with averaging at 3.

# %%
import matplotlib.pyplot as plt
import numpy as np

from theory.qsim.agp import broadened_spectral_function, pooled_sticks, qgt_directions
from theory.qsim.central_boson import disorder_pattern
from theory.qsim.spectral_ensemble import StarSetup, fixed_pattern_norms, fixed_pattern_spectrum

K0 = -0.027                                   # MHz
K_JITTER = K0 * (1 + np.array([-0.01, 0.0, 0.01]))
PHOTONS = [3, 8, 10]
AVERAGED = {3: 1000, 8: 20}                   # photons: patterns in the average of S2
C_MU = [3, 6, 12, 25]
W_SCAN_UNITS = np.geomspace(0.03, 300, 13)    # W / omega_H
FIXED = [disorder_pattern(np.random.default_rng(seed), 4, 1.0) for seed in range(3)]
OMEGA = np.geomspace(1e-6, 10, 400)           # MHz
SETUPS = {n: StarSetup(photon_number=n, storage_modes=4, coupling_mhz=0.02) for n in PHOTONS}


def heisenberg_scale(setup):
    """-> (omega_H, exactly degenerate fraction of the central spacings) at W = 0 (independent of the pattern)."""
    gaps = np.concatenate([fixed_pattern_spectrum(setup, FIXED[0], 0.0, k).spacings for k in K_JITTER])
    return float(np.median(gaps[gaps > 1e-9])), float(np.mean(gaps <= 1e-9))


def folded_angle(tensor):
    a = qgt_directions(tensor)["min_angle"]
    return min(a, np.pi - a)


SCALE = {n: heisenberg_scale(s) for n, s in SETUPS.items()}
for n, (omega_h, degenerate) in SCALE.items():
    print(f"{n:2d} photons: D = {len(fixed_pattern_spectrum(SETUPS[n], FIXED[0], 0.0, K0).energies):4d}, "
          f"omega_H = {omega_h * 1e3:.2f} kHz, degenerate central spacings at W = 0: {degenerate:.0%}")

# %% [markdown]
# ## S1. Fixed patterns at 3, 8 and 10 photons
#
# One row per photon number. Left: $\chi_K$ (solid) and $\chi_V$ (dashed) against $W/\omega_H$, pattern 0, one colour
# per $\mu$. Right: the angle of $n_\mathrm{min}$ from the $K$ axis ($0$ = $K$ is the softest direction, $\pi/2$ = $W$)
# against $W/\mu$; 3 patterns (markers). The paper: the angle goes from $\pi/2$ to $0$ near $W/\mu = 1$.

# %%
fixed = {}
for n, setup in SETUPS.items():
    omega_h = SCALE[n][0]
    w_scan = np.concatenate([[0.0], W_SCAN_UNITS * omega_h])
    fixed[n] = fixed_pattern_norms(setup, FIXED, w_scan, K_JITTER, [c * omega_h for c in C_MU])

fig, axes = plt.subplots(len(PHOTONS), 2, figsize=(11, 3.3 * len(PHOTONS)), squeeze=False)
for row, n in enumerate(PHOTONS):
    norms = fixed[n]
    for j, (c, color) in enumerate(zip(C_MU, ("C0", "C1", "C2", "C3"))):
        axes[row, 0].loglog(W_SCAN_UNITS, norms[0, 1:, j, 0, 0], "-o", ms=3, color=color, label=f"mu = {c} omega_H")
        axes[row, 0].loglog(W_SCAN_UNITS, norms[0, 1:, j, 1, 1], "--", color=color)
        for p, marker in enumerate(("o", "s", "^")):
            angles = [folded_angle(t) for t in norms[p, 1:, j]]
            axes[row, 1].semilogx(W_SCAN_UNITS / c, angles, marker + "-", ms=3, color=color)
    axes[row, 0].set_ylabel(f"{n} photons\nAGP norm")
    axes[row, 1].axhline(np.pi / 4, color="gray", lw=0.8)
    axes[row, 1].axvline(1, color="gray", ls=":", lw=0.8)
    axes[row, 1].set_ylabel("angle of n_min (rad)")
axes[0, 0].legend(fontsize=7)
axes[-1, 0].set_xlabel(r"$W/\omega_H$")
axes[-1, 1].set_xlabel(r"$W/\mu$")
fig.tight_layout()


def crossing(chi_k, chi_v):
    """-> W/omega_H where chi_K first rises above chi_V (log interpolation between scan points); 0 if already above."""
    ratio = np.log(chi_k / chi_v)
    if ratio[0] > 0:
        return 0.0
    k = np.argmax(ratio > 0)
    if ratio[k] <= 0:
        return np.nan
    x = np.log(W_SCAN_UNITS)
    return float(np.exp(x[k - 1] + (x[k] - x[k - 1]) * -ratio[k - 1] / (ratio[k] - ratio[k - 1])))


def summary(norms, label):
    """Print, per mu: chi at W = 0, the slope of the excess chi_K in W below mu, and W_c (chi_K = chi_V) per pattern."""
    small = W_SCAN_UNITS < min(C_MU)
    for j, c in enumerate(C_MU):
        excess = norms[0, 1:, j, 0, 0] - norms[0, 0, j, 0, 0]
        below = W_SCAN_UNITS < c
        slope = np.polyfit(np.log(W_SCAN_UNITS[below]), np.log(excess[below]), 1)[0] if np.all(excess[below] > 0) else np.nan
        cross = [crossing(norms[p, 1:, j, 0, 0], norms[p, 1:, j, 1, 1]) for p in range(norms.shape[0])]
        print(f"{label}, mu = {c:2d} omega_H: chi_K(0) = {norms[0, 0, j, 0, 0]:.3g}, chi_V(0) = {norms[0, 0, j, 1, 1]:.3g}; "
              f"excess chi_K slope {slope:.2f}; W_c/omega_H (chi_K = chi_V) = " + ", ".join(f"{x:.2g}" for x in cross)
              + "; W_c/mu = " + ", ".join(f"{x / c:.2g}" for x in cross))
    mus = np.array(C_MU, dtype=float)
    print(f"{label}: slope of chi_V(W = 0) in mu: {np.polyfit(np.log(mus), np.log(norms[0, 0, :, 1, 1]), 1)[0]:.2f} (paper -1); "
          f"of the excess chi_K at W = {W_SCAN_UNITS[small][-1]:.2g} omega_H: "
          f"{np.polyfit(np.log(mus), np.log(norms[0, 1:, :, 0, 0][small][-1] - norms[0, 0, :, 0, 0]), 1)[0]:.2f} (paper -3)")


for n in PHOTONS:
    summary(fixed[n], f"{n:2d} photons, fixed")

# %% [markdown]
# ## S2. Average over patterns
#
# The QGT averaged over random patterns (one $K = K_0$ each, no jitter), then the angle of $n_\mathrm{min}$ of the mean
# tensor; dotted: the fixed-pattern result of pattern 0 from S1. Same $\omega_H$ (it does not depend on the pattern).

# %%
averaged = {}
for n, count in AVERAGED.items():
    omega_h = SCALE[n][0]
    rng = np.random.default_rng(100)
    patterns = [disorder_pattern(rng, 4, 1.0) for _ in range(count)]
    w_scan = np.concatenate([[0.0], W_SCAN_UNITS * omega_h])
    averaged[n] = fixed_pattern_norms(SETUPS[n], patterns, w_scan, [K0], [c * omega_h for c in C_MU]).mean(axis=0, keepdims=True)

fig, axes = plt.subplots(1, len(AVERAGED), figsize=(5.5 * len(AVERAGED), 3.8), squeeze=False)
for ax, n in zip(axes[0], AVERAGED):
    for j, (c, color) in enumerate(zip(C_MU, ("C0", "C1", "C2", "C3"))):
        ax.semilogx(W_SCAN_UNITS / c, [folded_angle(t) for t in averaged[n][0, 1:, j]], "o-", ms=3, color=color,
                    label=f"mu = {c} omega_H")
        ax.semilogx(W_SCAN_UNITS / c, [folded_angle(t) for t in fixed[n][0, 1:, j]], ":", color=color)
    ax.axhline(np.pi / 4, color="gray", lw=0.8)
    ax.axvline(1, color="gray", ls=":", lw=0.8)
    ax.set_title(f"{n} photons, mean over {AVERAGED[n]} patterns", fontsize=9)
    ax.set_xlabel(r"$W/\mu$")
axes[0, 0].set_ylabel("angle of n_min (rad)")
axes[0, 0].legend(fontsize=7)
fig.tight_layout()
for n in AVERAGED:
    summary(averaged[n], f"{n:2d} photons, averaged")

# %% [markdown]
# ## S3. The collapse of $\Phi_K$ against $\omega/W$
#
# $\Gamma = 0.1\,\omega_H$, $W = (0.3, 1, 3, 10)\,\omega_H$; the $(\omega/W)^{-2}$ line dotted. Fixed pattern 0 (pooled over
# the 3 values of $K$) at 3 and 10 photons (8 photons: `w0_line_paper_protocol.py`, P2), and the mean over 200 patterns at 3.

# %%
S3_UNITS = [0.3, 1, 3, 10]


def phi_k(setup, patterns, kerrs, w, width):
    sectors = [fixed_pattern_spectrum(setup, p, w, k) for p in patterns for k in kerrs]
    f, wts = pooled_sticks(sectors, (1, 0))
    return broadened_spectral_function(f, wts, OMEGA, width)


rng = np.random.default_rng(200)
cases = [("3 photons, pattern 0", 3, FIXED[:1], K_JITTER), ("10 photons, pattern 0", 10, FIXED[:1], K_JITTER),
         ("3 photons, mean over 200 patterns", 3, [disorder_pattern(rng, 4, 1.0) for _ in range(200)], [K0])]
fig, axes = plt.subplots(1, len(cases), figsize=(5 * len(cases), 3.8))
for ax, (title, n, patterns, kerrs) in zip(axes, cases):
    omega_h = SCALE[n][0]
    for u in S3_UNITS:
        w = u * omega_h
        ax.loglog(OMEGA / w, phi_k(SETUPS[n], patterns, kerrs, w, 0.1 * omega_h), label=f"W = {u:g} omega_H")
    x = np.geomspace(1, 1e3, 5)
    ax.loglog(x, x**-2.0, "k:", label=r"$(\omega/W)^{-2}$")
    ax.set_ylim(1e-8, None)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(r"$\omega/W$")
axes[0].set_ylabel(r"$\Phi_K$")
axes[0].legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# ## S4. Where is the weight of $\Phi_V$ on the line?
#
# For $\chi_V \propto 1/\mu$ the paper needs $\Phi_V$ flat (a plateau) for $\omega \lesssim \mu$. If instead the weight sits
# below $\mu$, $\chi_V \approx \mu^{-4} \sum \omega^2 |V_{mn}|^2$; if above, $\chi_V$ does not depend on $\mu$. The
# fraction of the weight $\omega^2 |V_{mn}|^2$ (the large-$\mu$ form) and of $|V_{mn}|^2/\omega^2$ (the small-$\mu$ form)
# below each $\mu$, at $W = 0$, pattern 0.

# %%
for n, setup in SETUPS.items():
    omega_h = SCALE[n][0]
    f, wts = pooled_sticks([fixed_pattern_spectrum(setup, FIXED[0], 0.0, k) for k in K_JITTER], (0, 1))
    keep = (f > 0) & (wts > 0)
    f, wts = f[keep], wts[keep]
    fractions = [(np.sum((f**2 * wts)[f < c * omega_h]) / np.sum(f**2 * wts),
                  np.sum((wts / f**2)[f < c * omega_h]) / np.sum(wts / f**2)) for c in C_MU]
    median = f[np.argsort(f)][np.searchsorted(np.cumsum(wts[np.argsort(f)]), 0.5 * wts.sum())]
    print(f"{n:2d} photons: median frequency of |V_mn|^2 = {median / omega_h:.3g} omega_H, smallest {f.min() / omega_h:.3g} omega_H; "
          "fraction below mu (omega^2-weighted, 1/omega^2-weighted): "
          + ", ".join(f"mu = {c}: ({a:.2f}, {b:.2f})" for c, (a, b) in zip(C_MU, fractions)))
