"""Start-value guesses in the old positional layout, for the fits in ``fitting/fitting.py`` that the M1, storage and
qsim Experiments still use. The implementation is ``fitting/oscillation.py`` (the contract's decaying-sine fit);
these return its numbers as tuples. They go when those callers move to the named estimators."""
import numpy as np

from fitting.oscillation import guess_decaysin_params as _guess_decaysin
from fitting.oscillation import guess_freq  # noqa: F401 - (|f|, phase in rad) of the largest FFT component


def guess_sinusoidal_params(x, y):
    """(freq, amp, offset) of A sin(2 pi f x + phi) + C: FFT peak, half the peak-to-peak, mean."""
    return guess_freq(x, y)[0], np.ptp(y) / 2, np.mean(y)


def guess_decaysin_params(x, y):
    """(amp, freq, phase_deg, decay, offset) of A sin(2 pi f x + phi) exp(-(x - x0) / T) + y0 (zero-padded FFT for
    freq and phase, Hilbert envelope for amp and decay)."""
    g = _guess_decaysin(x, y)
    return g['amp'], g['freq'], g['phase_deg'], g['decay'], g['offset']
