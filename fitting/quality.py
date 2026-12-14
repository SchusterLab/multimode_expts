"""Small shared parts of the trust rules (the ``ok`` / ``reason`` of the estimators in ``fitting/``).

The criteria come from guan's autocal checks (branch ``labdev-autocal-night``, ``experiments/autocal/_checks.py``,
which passed the clean scans of the device and rejected fits to noise): the fitted feature must stand out from the
fit residuals (signal-to-noise), a fitted position must lie inside the scan with a margin (not at an edge), and a
fitted time or frequency must be one the scan resolves. numpy only; no labdev import.
"""
from __future__ import annotations

import numpy as np

NAN = float("nan")


def snr(y, yfit, amp) -> float:
    """|feature amplitude| / std of the fit residuals; 0 for flat or non-finite data. The amplitude is capped at the
    peak-to-peak of the data, so a fit that invents a large feature outside the data gains nothing."""
    y = np.asarray(y, float)
    yfit = np.asarray(yfit, float)
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(yfit))) or np.ptp(y) == 0 or not np.isfinite(amp):
        return 0.0
    res = float(np.std(y - yfit))
    return float(min(abs(float(amp)), float(np.ptp(y))) / max(res, 1e-12 * float(np.ptp(y))))


def noise_sigma(y) -> float:
    """White-noise sigma of a trace from its second differences (1.4826 MAD / sqrt(6)); a smooth signal adds little.
    Model free: unlike the fit residual it does not grow when the signal is not the fitted shape."""
    y = np.asarray(y, float)
    if y.size < 4:
        return NAN
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    s = 1.4826 * float(np.median(np.abs(d2 - np.median(d2)))) / np.sqrt(6)
    return s if s > 0 else float(np.std(d2) / np.sqrt(6))


def inside(x0, lo, hi, margin=0.1) -> bool:
    """x0 in [lo, hi] with ``margin`` (a fraction of the span) kept free at both ends."""
    lo, hi = min(lo, hi), max(lo, hi)
    m = margin * (hi - lo)
    return bool(np.isfinite(x0) and lo + m <= x0 <= hi - m)


def std_err(cov, i) -> float:
    """sqrt(cov[i, i]) or NaN (no covariance, or a fit that did not converge: scipy gives inf)."""
    try:
        v = float(np.asarray(cov, float)[i, i])
    except (TypeError, ValueError, IndexError):
        return NAN
    return float(np.sqrt(v)) if np.isfinite(v) and v >= 0 else NAN


def first_failure(checks) -> str:
    """The reason of the first failed check in ``checks`` [(passed, reason)], or '' when all pass."""
    for passed, reason in checks:
        if not passed:
            return reason
    return ""


def finite_xy(x, y, min_points=5):
    """-> (x, y, None) as float arrays, or (None, None, reason) when they cannot be fitted."""
    try:
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    except (TypeError, ValueError):
        return None, None, "x or y is not numeric"
    if x.size != y.size:
        return None, None, f"x has {x.size} points, y has {y.size}"
    if x.size < min_points:
        return None, None, f"{x.size} points, need at least {min_points}"
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None, None, "non-finite values in x or y"
    if np.ptp(y) == 0:
        return None, None, "y is constant (no signal)"
    if np.ptp(x) == 0:
        return None, None, "x is constant"
    return x, y, None


def result_scalars(result: dict, prefix: str) -> dict:
    """The h5-safe numbers of an estimator result, for an Experiment's data dict: every public int / float / bool
    value as float, with ``prefix`` (``ok`` becomes ``<prefix>ok`` = 1.0 or 0.0). Strings and private ``_`` keys are
    left out (slab's save_data writes every value as an array)."""
    out = {}
    for k, v in result.items():
        if k.startswith("_") or isinstance(v, str):
            continue
        if isinstance(v, (bool, np.bool_, int, float, np.integer, np.floating)):
            out[prefix + k] = float(v)
    return out
