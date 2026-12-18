"""Small shared parts of the checks (``check_<thing>`` in ``fitting/``; the contract is ``fitting/contract.py``).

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


def first_failure(checks) -> str:
    """The reason of the first failed check in ``checks`` [(passed, reason)], or '' when all pass."""
    for passed, reason in checks:
        if not passed:
            return reason
    return ""
