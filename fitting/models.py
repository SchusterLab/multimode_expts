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


def rabi_rate(x, f0, rabi):
    """Generalised Rabi rate sqrt(rabi^2 + (x - f0)^2) (cyclic, MHz) of a drive at frequency x (MHz): the oscillation
    rate of a chevron row. rabi is the rate on resonance; a pi pulse there lasts 1 / (2 rabi)."""
    return np.sqrt(rabi ** 2 + (np.asarray(x, float) - f0) ** 2)


def vacuum_parity(x, offset, contrast, gain_to_alpha):
    """Parity of vacuum displaced by alpha = gain_to_alpha * x: offset + contrast exp(-2 |alpha|^2)."""
    return offset + contrast * np.exp(-2 * (gain_to_alpha * np.asarray(x, float)) ** 2)


def exp_decay2(x, offset, amp, T1, amp_ge, T1_ge):
    """offset + amp exp(-x / T1) + amp_ge exp(-x / T1_ge): the ef T1 (pi_ge pi_ef, wait x, pi_ge). f decays to e with
    T1, e to g with T1_ge, and the closing pi_ge swaps g and e, so with the levels y_g, y_e, y_f of the three states
    and P_e = T1_ge / (T1_ge - T1) (exp(-x / T1_ge) - exp(-x / T1)): offset = y_e, amp_ge = (y_g - y_e) T1_ge /
    (T1_ge - T1) (plus any e population left by the preparation), amp = y_f - y_e - amp_ge. Written with free
    amplitudes, the model has no singularity at T1 = T1_ge."""
    x = np.asarray(x, float)
    return offset + amp * np.exp(-x / T1) + amp_ge * np.exp(-x / T1_ge)


MODELS = {f.__name__: f for f in (exp_decay, parity_decay, decaysin, gaussdecaysin, lorentzian, hanger, gaussian,
                                  cos_fringe, rabi_rate, vacuum_parity, exp_decay2)}
