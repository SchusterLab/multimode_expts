"""Decaying-sine fit shared by the Rabi and Ramsey estimators (``fitting/rabi.py``, ``fitting/ramsey.py``).

y = amp sin(2 pi freq x + phase) env(x - x0) + offset, env exp(-x/decay) ('exp') or exp(-(x/decay)^2) ('gauss'),
x0 fixed (the decay origin is not a free parameter: it only rescales amp). Start values: the given ones, the
rest from ``guess_decaysin_params`` (zero-padded FFT for freq and phase, Hilbert envelope for amp and decay); four
starts with the phase shifted by 0, 90, 180 and 270 degrees; the lowest residual wins. Bounds (the lab's
``fitdecaysin`` bounds): amp in [0, 1.5 ptp(y)], freq in [0.1 / span, max(50 / span, Nyquist of the step)], phase in
[-360, 360] deg, decay >= 0.1 span, offset within the data range widened by 0.1 ptp.
"""
from __future__ import annotations

import numpy as np

from fitting.contract import Fit, fit_model

PARAMS = ("amp", "freq", "phase_deg", "decay", "offset")


def guess_freq(x, y):
    """(|f|, phase in rad) of the largest non-zero FFT component of y (x evenly spaced)."""
    from scipy.fft import rfft, rfftfreq

    yf = rfft(np.asarray(y, float) - np.mean(y))
    xf = rfftfreq(len(x), x[1] - x[0])
    k = int(np.argmax(np.abs(yf[1:]))) + 1
    return float(abs(xf[k])), float(np.angle(yf[k]))


def guess_decaysin_params(x, y) -> dict:
    """Start values {amp, freq, phase_deg, decay, offset} of a decaying sine (module doc)."""
    from scipy.fft import rfft, rfftfreq

    x, y = np.asarray(x, float), np.asarray(y, float)
    offset = float(np.mean(y))
    yc = y - offset
    npad = max(4 * len(yc), 1024)
    yf = rfft(yc, n=npad)
    xf = rfftfreq(npad, x[1] - x[0])
    mag = np.abs(yf)
    mag[0] = 0
    k = int(np.argmax(mag))
    freq = float(xf[k])
    phase_deg = float(np.degrees(np.angle(yf[k]))) + 90       # rfft is a cosine; a sine is 90 deg later
    span = float(x[-1] - x[0])
    try:
        from scipy.signal import hilbert
        env = np.abs(hilbert(yc))
        m = env > 0.15 * np.max(env)
        if np.sum(m) > 5:
            c = np.polyfit(x[m], np.log(np.clip(env[m], 1e-20, None)), 1)
            decay = -1.0 / c[0] if c[0] < -1e-10 else span
            amp = float(np.exp(c[1]))
        else:
            amp, decay = float(np.ptp(y) / 2), span
    except Exception:      # noqa: BLE001
        amp, decay = float(np.ptp(y) / 2), span
    return dict(amp=max(amp, 1e-10), freq=freq, phase_deg=phase_deg,
                decay=float(np.clip(decay, 0.1 * span, 50 * span)), offset=offset)


def max_freq(x) -> float:
    """Upper bound of the fitted frequency: the Nyquist frequency of the smallest step (the storage Ramsey of 376
    points at 8 us has 60 fringes). Above it a sampled sine is an alias of one below it, with the same residual: the
    bound was 50 periods in the scan when that was higher (scans of fewer than ~100 points), and a 24-point Floquet
    chevron row fitted its 3.85 MHz alias instead of 0.26 MHz (stream J, 12-18)."""
    x = np.asarray(x, float)
    steps = np.diff(np.sort(x))
    steps = steps[steps > 0]
    return 0.5 / float(np.min(steps)) if steps.size else 0.0


def bounds(x, y) -> dict:
    span = float(np.ptp(x))
    lo, hi = float(np.min(y)), float(np.max(y))
    ptp = (hi - lo) or 1e-10
    return dict(amp=(0.0, 1.5 * ptp), freq=(0.1 / span, max_freq(x)), phase_deg=(-360.0, 360.0),
                decay=(0.1 * span, np.inf), offset=(lo - 0.1 * ptp, hi + 0.1 * ptp))


def _wrap720(ph):
    while ph > 360:
        ph -= 720
    while ph < -360:
        ph += 720
    return ph


def fit_decaysin(x, y, *, start: dict | None = None, envelope="exp", x0=0.0) -> tuple[Fit | None, str]:
    """Decaying-sine fit (module doc). start: some or all of amp, freq, phase_deg, decay, offset; the rest is
    guessed. -> (Fit, '') or (None, reason)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = dict(start or {})
    missing = [k for k in PARAMS if s.get(k) is None]
    if missing:
        g = guess_decaysin_params(x, y)
        s.update({k: g[k] for k in missing})
    starts = [dict(s, phase_deg=_wrap720(float(s["phase_deg"]) + d)) for d in (0, 90, 180, 270)]
    return fit_model("decaysin" if envelope == "exp" else "gaussdecaysin", x, y, starts, fixed=dict(x0=float(x0)),
                     bounds=bounds(x, y))


def wrap180(ph) -> float:
    """A phase in degrees wrapped to [-180, 180]."""
    ph = float(ph)
    return ph - 360 if ph > 180 else ph + 360 if ph < -180 else ph


def positional(result: dict, names=("amp", "freq", "phase_deg", "decay", "offset", "x0")):
    """(p, cov) in the old positional layout of a decaying-sine result: p = [amp, freq, phase_deg, decay, offset, x0]
    and a diagonal covariance from the errors (NaN when the fit failed). Only for the notebooks that still index
    ``data['fit_avgi']`` after ``RamseyFitting`` / ``AmplitudeRabiFitting`` (docs/labdev/fitting-contract.md, "Left
    for storage and later"); it goes when they move to the named results."""
    p = np.array([float(result.get(n, np.nan)) for n in names])
    e = np.array([float(result.get(f"{n}_err", np.nan)) for n in names])
    return p, np.diag(e ** 2)
