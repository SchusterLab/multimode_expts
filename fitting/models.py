"""Model curves with named parameters, for the estimators of ``fitting/contract.py``.

Each model is a pure numpy function ``f(x, <name>=..., ...)``. The parameter names are the names of the physics
values in the estimator results (``T1``, ``f0``, ``freq`` ...), so a result dict holds everything a figure needs to
draw its curve: ``contract.curve(result, x)`` looks the model up here by ``result["model"]`` and takes its
parameters from the result by name. No positional parameter lists.

Units follow the data: x in us or MHz (or DAC gain), y in ADC units or a population.
"""
from __future__ import annotations

import numpy as np


def exp_decay(x, offset, amp, T1):
    """offset + amp exp(-x / T1)."""
    return offset + amp * np.exp(-np.asarray(x, float) / T1)


def parity_decay(x, offset, amp, T1, fock=1):
    """Parity signal of |fock> after a wait x for pure decay: offset + amp (1 - 2 exp(-x / T1)) ** fock."""
    return offset + amp * (1 - 2 * np.exp(-np.asarray(x, float) / T1)) ** fock


def decaysin(x, amp, freq, phase_deg, decay, offset, x0=0.0):
    """amp sin(2 pi freq x + phase) exp(-(x - x0) / decay) + offset (Rabi, Ramsey with an exponential envelope).
    amp is the amplitude at x = x0."""
    x = np.asarray(x, float)
    return amp * np.sin(2 * np.pi * freq * x + np.radians(phase_deg)) * np.exp(-(x - x0) / decay) + offset


def gaussdecaysin(x, amp, freq, phase_deg, decay, offset, x0=0.0):
    """amp sin(2 pi freq x + phase) exp(-((x - x0) / decay)^2) + offset (Ramsey with a Gaussian envelope)."""
    x = np.asarray(x, float)
    return amp * np.sin(2 * np.pi * freq * x + np.radians(phase_deg)) * np.exp(-((x - x0) / decay) ** 2) + offset


def lorentzian(x, offset, height, f0, width):
    """offset + height / (1 + (x - f0)^2 / width^2); width is the half width at half maximum, height < 0 a dip."""
    return offset + height / (1 + (np.asarray(x, float) - f0) ** 2 / width ** 2)


def hanger(x, f0, Qi, Qe, phi, scale, a0, slope):
    """|S21| of a hanger resonator with an asymmetry phase phi and a linear background slope (the lab's
    ``hangerS21func_sloped``): a0 + |scale (1 - Q0/Qe e^{i phi} / (1 + 2i Q0 (x - f0) / f0))| - scale (1 - Q0/Qe)
    + slope (x - f0), with 1/Q0 = 1/Qi + 1/Qe."""
    x = np.asarray(x, float)
    q0 = 1 / (1 / Qi + 1 / Qe)
    s21 = scale * (1 - q0 / Qe * np.exp(1j * phi) / (1 + 2j * q0 * (x - f0) / f0))
    return a0 + np.abs(s21) - scale * (1 - q0 / Qe) + slope * (x - f0)


def gaussian(x, offset, height, center, sigma):
    """offset + height exp(-((x - center) / sigma)^2) (the error-amplification product peak)."""
    return offset + height * np.exp(-((np.asarray(x, float) - center) / sigma) ** 2)


def cos_fringe(x, offset, amp, phase0_deg):
    """offset + amp cos(x - phase0), x in degrees (a Ramsey phase sweep)."""
    return offset + amp * np.cos(np.radians(np.asarray(x, float) - phase0_deg))


MODELS = {f.__name__: f for f in (exp_decay, parity_decay, decaysin, gaussdecaysin, lorentzian, hanger, gaussian,
                                  cos_fringe)}
