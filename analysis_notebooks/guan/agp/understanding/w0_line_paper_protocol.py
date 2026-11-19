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
# # The $W = 0$ line of the central boson with the protocol of Kim and Polkovnikov
#
# Same checks as `kim_polkovnikov_cxxz.py` (R1 to R3), on the line $W = 0$ where the dark modes decouple. The
# preserving direction is $K$ ($\partial H/\partial K = n_0(n_0-1)/2$), the breaking one is $W$
# ($\partial H/\partial W = V = \sum_s \epsilon_s n_s$).
#
# Protocol, as close to the paper as we can:
#
# - **one fixed pattern direction** $\epsilon$ (unit RMS), $W$ varied along it; no average over patterns. A few
#   patterns are shown separately;
# - 3 values of the preserving parameter $K$ within $\pm 1\%$, pooled (the paper does this with $h$);
# - the central 50% of the eigenstates as $|n\rangle$; exactly degenerate pairs dropped (dark modes at $W = 0$);
# - Gaussian broadening $\Gamma = \beta\,\omega_H$, $\omega_H$ the median level spacing of the central states at $W = 0$
#   (exact degeneracies left out);
# - cutoff $\mu = c\,\omega_H$. In the c-XXZ run at $L = 12$, the paper's $\mu = 2L/D_s$ was $3.2\,\omega_H$.

# %%
import matplotlib.pyplot as plt
import numpy as np

from theory.qsim.agp import broadened_spectral_function, pooled_qgt, pooled_sticks, qgt_directions
from theory.qsim.central_boson import disorder_pattern
from theory.qsim.spectral_ensemble import StarSetup, fixed_pattern_spectrum

SETUP = StarSetup(photon_number=8, storage_modes=4, coupling_mhz=0.02)
K0 = -0.027                               # MHz
K_JITTER = K0 * (1 + np.array([-0.01, 0.0, 0.01]))
PATTERNS = [disorder_pattern(np.random.default_rng(seed), SETUP.storage_modes, 1.0) for seed in range(3)]
OMEGA = np.geomspace(1e-6, 10, 400)       # MHz


def spectra(pattern, w):
    return [fixed_pattern_spectrum(SETUP, pattern, w, k) for k in K_JITTER]


def phi(sector_list, direction, width):
    f, wts = pooled_sticks(sector_list, direction)
    return broadened_spectral_function(f, wts / 1.0, OMEGA, width)


on_line = spectra(PATTERNS[0], 0.0)
gaps = np.concatenate([s.spacings for s in on_line])
OMEGA_H = float(np.median(gaps[gaps > 1e-9]))
dim = len(on_line[0].energies)
print(f"{SETUP.photon_number} photons, {SETUP.storage_modes} storage modes: D = {dim}; at W = 0: omega_H = {OMEGA_H * 1e3:.3f} kHz, "
      f"bandwidth {np.ptp(on_line[0].energies):.3f} MHz, exactly degenerate spacings {np.mean(gaps <= 1e-9):.0%} of the central ones")

# %% [markdown]
# ## P1. On the line $W = 0$: does $\Phi_K \to 0$ at low frequency, while $\Phi_V$ stays finite?
#
# $\Gamma = 0.5\,\omega_H$ (Fig. 3a of the paper). The dotted line marks $\omega_H$. Weights are pooled over the 3 values of
# $K$, so each curve is divided by 3.

# %%
fig, ax = plt.subplots(figsize=(6, 4))
for name, n in (("K (preserving)", (1, 0)), ("V (breaking)", (0, 1))):
    ax.loglog(OMEGA, phi(on_line, n, 0.5 * OMEGA_H) / len(K_JITTER), label=name)
ax.axvline(OMEGA_H, color="gray", ls=":", lw=0.8)
ax.set_xlabel(r"$\omega$ (MHz)")
ax.set_ylabel(r"$\Phi_n(\omega)$")
ax.set_ylim(1e-8, None)
ax.set_title(f"W = 0, K = {K0 * 1e3:.0f} kHz, pattern 0, Gamma = 0.5 omega_H", fontsize=9)
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## P2. Near $W = 0$: does $\Phi_K \sim W^2/\omega^2$, collapsing against $\omega/W$?
#
# $\Gamma = 0.1\,\omega_H$ (Fig. 17). Right: against $\omega/W$, with the $(\omega/W)^{-2}$ line. One row per pattern.

# %%
P2_W = np.array([0.3, 1, 3, 10]) * OMEGA_H
fig, axes = plt.subplots(len(PATTERNS), 2, figsize=(11, 3.3 * len(PATTERNS)), squeeze=False)
for row, pattern in enumerate(PATTERNS):
    for w in P2_W:
        y = phi(spectra(pattern, w), (1, 0), 0.1 * OMEGA_H) / len(K_JITTER)
        axes[row, 0].loglog(OMEGA, y, label=f"W = {w / OMEGA_H:g} omega_H")
        axes[row, 1].loglog(OMEGA / w, y)
    x = np.geomspace(1, 1e3, 5)
    axes[row, 1].loglog(x, x**-2.0, "k:", label=r"$(\omega/W)^{-2}$")
    axes[row, 0].set_ylabel(f"pattern {row}\n" + r"$\Phi_K(\omega)$")
    axes[row, 0].axvline(OMEGA_H, color="gray", ls=":", lw=0.8)
    for ax in axes[row]:
        ax.set_ylim(1e-8, None)
axes[0, 0].legend(fontsize=7)
axes[0, 1].legend(fontsize=7)
axes[-1, 0].set_xlabel(r"$\omega$ (MHz)")
axes[-1, 1].set_xlabel(r"$\omega/W$")
fig.tight_layout()

# %% [markdown]
# ## P3. AGP norms against $W$: does $\chi_K$ grow as $W^2/\mu^3$, cross $\chi_V$ at $W \sim \mu$, and does $n_\mathrm{min}$ switch?
#
# Left: $\chi_K$ (solid) and $\chi_V$ (dashed) for several $\mu = c\,\omega_H$, pattern 0. Middle: the excess
# $[\chi_K(W) - \chi_K(0)]\mu^3/W^2$ and $\chi_V\,\mu$. Right: the angle of $n_\mathrm{min}$ from the $K$ axis against
# $W/\mu$, all patterns (marker per pattern).

# %%
C_MU = [3, 6, 12, 25]
W_SCAN = np.geomspace(0.03, 300, 16) * OMEGA_H
mus = [c * OMEGA_H for c in C_MU]
scan = {row: {w: spectra(p, w) for w in W_SCAN} for row, p in enumerate(PATTERNS)}
base = {row: spectra(p, 0.0) for row, p in enumerate(PATTERNS)}


def tensor(sector_list, mu):
    return np.mean([pooled_qgt([s], mu) for s in sector_list], axis=0)


fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
for mu, color in zip(mus, ("C0", "C1", "C2", "C3")):
    t = np.array([tensor(scan[0][w], mu) for w in W_SCAN])
    t0 = tensor(base[0], mu)
    ax1.loglog(W_SCAN * 1e3, t[:, 0, 0], "-o", ms=3, color=color, label=f"chi_K, mu = {mu / OMEGA_H:g} omega_H")
    ax1.loglog(W_SCAN * 1e3, t[:, 1, 1], "--", color=color)
    excess = t[:, 0, 0] - t0[0, 0]
    ax2.loglog(W_SCAN * 1e3, np.where(excess > 0, excess, np.nan) * mu**3 / W_SCAN**2, "-o", ms=3, color=color)
    ax2.loglog(W_SCAN * 1e3, t[:, 1, 1] * mu, "--", color=color)
    for row, marker in zip(scan, ("o", "s", "^")):
        tr = [tensor(scan[row][w], mu) for w in W_SCAN]
        a = np.array([qgt_directions(m)["min_angle"] for m in tr])
        ax3.semilogx(W_SCAN / mu, np.minimum(a, np.pi - a), marker + "-", ms=3, color=color,
                     label=f"mu = {mu / OMEGA_H:g} omega_H" if row == 0 else None)
    small = W_SCAN < mu
    slope = np.polyfit(np.log(W_SCAN[small]), np.log(excess[small]), 1)[0] if np.all(excess[small] > 0) and small.sum() > 2 else np.nan
    above = t[:, 0, 0] > t[:, 1, 1]
    first = W_SCAN[np.argmax(above)] if above.any() else np.nan
    print(f"mu = {mu / OMEGA_H:4g} omega_H: chi_K(0) = {t0[0, 0]:.3g}, chi_V(0) = {t0[1, 1]:.3g}; slope of the excess chi_K in W "
          f"for W < mu: {slope:.2f}; first W with chi_K > chi_V: {first / OMEGA_H:.3g} omega_H (W/mu = {first / mu:.2f})")
ax1.set_xlabel("W (kHz)")
ax1.set_ylabel("AGP norm")
ax1.legend(fontsize=6)
ax2.set_xlabel("W (kHz)")
ax2.set_ylabel(r"$[\chi_K - \chi_K(0)]\mu^3/W^2$ (solid), $\chi_V\mu$ (dashed)")
ax3.axhline(np.pi / 4, color="gray", lw=0.8)
ax3.set_xlabel(r"$W/\mu$")
ax3.set_ylabel("angle of n_min from the K axis (rad)")
ax3.legend(fontsize=7)
fig.tight_layout()
