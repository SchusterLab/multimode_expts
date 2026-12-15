"""Displacement cavity Ramsey of one Kerr-nonlinear mode: P(vacuum) after D(beta) U(t) D(alpha) |0>.

Sequence (``CavityDisplacementRamseyExperiment``): displace the mode by alpha, wait t, displace again
by the same amplitude with the pulse phase advanced by 360 * rf * t (rf: the virtual Ramsey detuning),
then a photon-selective qubit pi pulse reads the vacuum population.

Conventions (as ``theory/qsim/central_boson.py``): cyclic MHz (H/h), time in us. In the frame of the
drive, H/h = D n + (K/2) n (n - 1), with D = f_mode - f_drive and K = f(1->2) - f(0->1), the device
sign (as the config value ``manipulate.kerr``). The phase advance of the second pulse adds -rf to the
one-photon frequency (checked on the device: a drive 100 kHz higher makes the fringe 100 kHz faster),
so the functions here take ``detuning`` = D - rf.

With p_n = e^{-|alpha|^2} |alpha|^2n / n! (Poisson) and theta_n = 2 pi (n detuning + (K/2) n (n-1)) t + n phi0,

    P0(t) = | sum_n (-1)^n p_n exp(-i theta_n) |^2
          = | sum_n (-|alpha|^2)^n / n! exp(-i theta_n) |^2 e^{-2 |alpha|^2}.

phi0 is the phase of the second displacement relative to the first at t = 0. At phi0 = 0 the second
pulse adds to the first (P0(0) = e^{-4 |alpha|^2}); at phi0 = pi it undoes it (P0(0) = 1).

For K = 0 the sum is a coherent-state overlap (``rigid_ramsey_p0``):
P0 = exp(-2 |alpha|^2 (1 + cos(2 pi detuning t + phi0))). The n = 0 <-> 1 beat has no Kerr shift, so a
fit of that rigid form per trace measures a frequency between the n = 0 <-> 1 beat and the Kerr-shifted
beats; its slope against |alpha|^2 is not K.

Pure numerics (numpy and the standard library).
"""
from __future__ import annotations

from math import exp, lgamma, log

import numpy as np


def poisson_cutoff(alpha2: float, tol: float = 1e-12) -> int:
    """Smallest n_max such that the Poisson(alpha2) weight of all n > n_max is below ``tol``.

    That weight bounds the error of the truncated amplitude sum, so P0 is exact to ~2 tol.
    """
    lam = float(alpha2)
    if not lam > 0:
        return 0
    n = int(np.floor(lam)) + 1
    while True:
        r = lam / (n + 2)                       # ratio p_{k+1} / p_k for k >= n + 1
        log_p = (n + 1) * log(lam) - lam - lgamma(n + 2)      # log p_{n+1}
        if log_p < 0 and exp(log_p) / (1 - r) < tol:
            return n
        n += 1


def _poisson_weights(alpha2: float, n_max: int) -> np.ndarray:
    n = np.arange(n_max + 1)
    if alpha2 <= 0:
        return (n == 0).astype(float)
    log_fact = np.array([lgamma(k + 1) for k in n])
    return np.exp(n * np.log(alpha2) - alpha2 - log_fact)


def kerr_ramsey_p0(t, alpha2, detuning, kerr, phi0=0.0, n_max=None):
    """P(vacuum) of the displacement Ramsey with Kerr, exact in the Fock basis.

    t: wait times (us, scalar or array). alpha2: |alpha|^2 of each displacement (scalar).
    detuning: D - rf (MHz), the one-photon frequency in the frame of the second pulse.
    kerr: K (MHz), H/h = detuning n + (K/2) n (n - 1). phi0: phase of the second pulse at t = 0 (rad), a scalar
    or an array (then the result has the shape t.shape + phi0.shape; one Fock-phase matrix serves all phi0).
    n_max: highest Fock number in the sum; default from ``poisson_cutoff(alpha2)``.
    Returns an array with the shape of t (and phi0), each value in [0, 1].
    """
    t = np.asarray(t, float)
    phi0 = np.asarray(phi0, float)
    a2 = float(alpha2)
    if n_max is None:
        n_max = poisson_cutoff(a2)
    n = np.arange(int(n_max) + 1)
    w = (-1.0) ** n * _poisson_weights(a2, int(n_max))
    rate = n * detuning + 0.5 * kerr * n * (n - 1)          # MHz, per Fock state
    fock_phase = np.exp(-2j * np.pi * np.multiply.outer(t, rate))                  # t x n
    amp = fock_phase @ (w[:, None] * np.exp(-1j * np.multiply.outer(n, phi0.ravel())))   # t x phi0
    return (np.abs(amp) ** 2).reshape(t.shape + phi0.shape)


def kerr_ramsey_p0_dephased(alpha2, n_max=None):
    """Time (phase) average of ``kerr_ramsey_p0`` when all Fock phases are random: sum_n p_n^2.

    Equal to e^{-2 |alpha|^2} I0(2 |alpha|^2), the cos average of the rigid form. It does not depend on
    detuning, K or phi0.
    """
    a2 = float(alpha2)
    if n_max is None:
        n_max = poisson_cutoff(a2)
    p = _poisson_weights(a2, int(n_max))
    return float(np.sum(p * p))


def rigid_ramsey_p0(t, alpha2, detuning, phi0=0.0):
    """The K = 0 limit of ``kerr_ramsey_p0`` in closed form (a rigid coherent state):

    P0 = exp(-2 |alpha|^2 (1 + cos(2 pi detuning t + phi0))).

    From sum_n (-a2 e^{-i psi})^n / n! = exp(-a2 e^{-i psi}), psi = 2 pi detuning t + phi0.
    """
    t = np.asarray(t, float)
    return np.exp(-2 * float(alpha2) * (1 + np.cos(2 * np.pi * detuning * t + phi0)))
