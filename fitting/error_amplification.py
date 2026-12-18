"""Error amplification (``ErrorAmplificationExperiment``; autocal's pi gain and frequency scans): the product peak of
the rows, its Gaussian fit and the check of the fit.

The method of arXiv:2406.08295: each row is the readout after N repetitions of the pulse, against the scanned value
(gain, frequency, phase). Scaled so that the right final state reads 1 and the other 0 (with the single-shot levels
Ig and Ie of the run), the product of the rows is a narrow peak at the right value; it is normalised to its maximum.

``ea_product(rows, levels, state_fin)``: that product. ``fit_error_amplification(x, prod)``: a Gaussian
y = offset + height exp(-((x - center) / sigma)^2) (``fitting.models.gaussian``) from the lab's ``fitgaussian``
start (offset the minimum, height the range, center at the maximum, sigma a tenth of the scan); ``periodic`` rolls
the peak to the middle of the scan first and wraps the centre back (for a phase scan; it biases a gain or frequency
scan near its edges). ``drop_spike``: on the v2 path the first point of a scan often reads high in every row (12-11/12:
8 of 16 sideband frequency scans; 0.45 mA f1-g2 c6vc4: the fit took point 0 in 4 retries while the real peak sat at
1998.09 MHz); when the maximum is point 0 and point 1 is below half of it (a real peak at the edge is wider than one
point), point 0 is left out and the product normalised again (``first_point_dropped``). The result also has r2, the
fraction of the variance the fit explains.

``check_error_amplification(fit)`` (autocal's ``gaussian`` check; 10-19: clean ladder scans R^2 0.98-1.00, an e0-f0
scan at a wrong gain, broad with a second rise at the edge, R^2 0.71, and a three-point gain peak on a noisy
baseline 0.79): the centre inside the scan with ``margin`` (10 %), height >= ``min_amp`` (0.3), snr >= ``min_snr``
(4), r2 >= ``min_r2`` (0.9), sigma between 1 % and 60 % of the scan. Returns (reason, edge_only): edge_only is True
for a clean peak that is only too close to the edge (the centre still inside the scan), so the step may move the
window. ``ea_baseline(prod)``: a scan that holds a swap resonance has a narrow peak over a low baseline; rows bright
everywhere (product median >= 0.5) mean the swap does nothing in the window (12-13, 0.40 mA M1-S5 cf5hb: median 0.7,
a fit with R^2 0.14 passed through the symmetry fallback and was written).

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import quality as Q
from fitting.contract import Estimate, checks, failed, finite_xy, fit_model, from_fit
from fitting.quality import inside


TRUST = dict(min_amp=0.3, min_snr=4.0, min_r2=0.9, margin=0.1)     # the trust rule of ErrorAmplificationExperiment


class EAFit(Estimate, total=False):
    center: float
    center_err: float
    height: float
    height_err: float
    sigma: float
    sigma_err: float
    offset: float
    offset_err: float
    r2: float
    lo: float
    hi: float
    first_point_dropped: bool


def ea_product(rows, levels, state_fin):
    """The normalised product of the rows (module doc). rows: avg I [N, x]; levels: (Ig, Ie); state_fin: the readout
    state ('g' or 'e') when the pulse is right."""
    ig, ie = (float(v) for v in levels)
    rows = np.asarray(rows, float)
    if state_fin == "g":
        scaled = (rows - ie) / (ig - ie)
    elif state_fin == "e":
        scaled = (rows - ig) / (ie - ig)
    else:
        raise ValueError("Invalid state_fin. Must be 'g' or 'e'.")
    prod = np.prod(scaled, axis=0)
    return prod / prod.max()


def r_squared(y, yfit) -> float:
    y = np.asarray(y, float)
    tot = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - np.asarray(yfit, float)) ** 2) / tot) if tot > 0 else 0.0


def fit_error_amplification(x, prod, *, periodic=False, drop_spike=False) -> EAFit:
    """Gaussian fit of the product peak (module doc). The fitted points (after ``drop_spike``) are ``_x``, ``_y``."""
    rule = "error amplification peak"
    xx, yy, why = finite_xy(x, prod, min_points=5)
    if why:
        return failed(EAFit, rule, why, first_point_dropped=False, _x=np.empty(0), _y=np.empty(0))
    dropped = False
    if drop_spike and yy.size > 5 and int(np.argmax(yy)) == 0 and yy[1] < 0.5 * yy[0]:
        xx, yy, dropped = xx[1:], yy[1:] / yy[1:].max(), True
    n = yy.size
    dx = (xx[-1] - xx[0]) / (n - 1)
    shift = n // 2 - int(np.argmax(yy)) if periodic else 0
    yf = np.roll(yy, shift)
    start = dict(offset=float(np.min(yf)), height=float(np.ptp(yf)), center=float(xx[int(np.argmax(yf))]),
                 sigma=float(np.ptp(xx)) / 10)
    fit, why = fit_model("gaussian", xx, yf, [start])
    lo, hi = float(xx.min()), float(xx.max())
    if fit is None:
        return failed(EAFit, rule, why, lo=lo, hi=hi, first_point_dropped=dropped, _x=xx, _y=yy)
    if shift:        # back to the scan: the centre wraps into [x0, x0 + period)
        period = xx[-1] - xx[0] + dx
        fit.values["center"] = xx[0] + (fit.values["center"] - shift * dx - xx[0]) % period
        fit.yfit = fit(xx)
    out = from_fit(EAFit, rule, fit, xx, yy, amp=fit.values["height"], lo=lo, hi=hi, first_point_dropped=dropped,
                   r2=r_squared(yy, fit.yfit), _x=xx, _y=yy)
    out["sigma"] = abs(out["sigma"])
    return out


def check_error_amplification(fit: dict, *, min_amp=0.3, min_snr=4.0, min_r2=0.9, margin=0.1) -> tuple[str, bool]:
    """The check of the product peak (module doc): (reason, edge_only); reason '' when it passes."""
    x0, ys, sig, s, r2 = fit["center"], fit["height"], fit["sigma"], fit["snr"], fit["r2"]
    lo, hi = fit["lo"], fit["hi"]
    span = hi - lo
    ok_in = inside(x0, lo, hi, margin)
    width_ok = 0.01 * span < abs(sig) < 0.6 * span
    if ok_in and ys >= min_amp and s >= min_snr and r2 >= min_r2 and width_ok:
        return "", False
    reason = (Q.Why('center at the edge', Q.EDGE) if not ok_in else Q.Why('low contrast', Q.NOISE) if ys < min_amp else
              Q.Why('low signal-to-noise', Q.NOISE) if s < min_snr else
              Q.Why(f'the fit does not describe the pattern (R^2 {r2:.2f} < {min_r2})', Q.NOISE) if r2 < min_r2 else
              Q.Why('width out of range', Q.SHAPE))
    edge_only = bool(lo < x0 < hi and ys >= min_amp and s >= min_snr and r2 >= min_r2 and width_ok)
    return reason, edge_only


def ea_baseline(prod, max_median=0.5) -> tuple[bool, float]:
    """(ok, median of the product): module doc."""
    med = float(np.median(np.asarray(prod, float)))
    return med < max_median, med


# ------------------------------------------------------------------------------------- the N = 1 map of a sideband
class N1MapFit(Estimate, total=False):
    center: float
    center_err: float
    spread: float
    rows: int
    rows_fit: int
    lo: float
    hi: float


N1_AUTOCAL = dict(min_rows=3, max_spread=0.05)
N1_TRUST = N1_AUTOCAL


def ea_success(avgi, levels, n_pulses, start_e):
    """success[N, y, x] of a 2D error amplification (``ErrorAmplification2DExperiment``): the probability that N
    pulses did what a perfect pulse does (odd N: the state moved, even N: it came back), from the readout scaled with
    the single-shot levels (Ig, Ie), clipped to [0, 1]. start_e: the start state reads as e."""
    ig, ie = (float(v) for v in levels)
    pe = (np.asarray(avgi, float) - ig) / (ie - ig)
    succ = np.empty_like(pe)
    for i, n in enumerate(np.atleast_1d(n_pulses)):
        moved = int(n) % 2 == 1
        succ[i] = (1 - pe[i]) if (start_e == moved) else pe[i]
    return np.clip(succ, 0, 1)


def fit_n1_map(x, success, *, min_height=0.15) -> N1MapFit:
    """The single-pulse (N = 1) optimum of a sideband from a map success[row, x] (one row per pulse length or gain;
    autocal's ``n1_map``, losssplit ``run_n1``): per row a Gaussian (``fitting.models.gaussian``, the start of
    losssplit: height the range, centre at the maximum, width 0.4 MHz in its exp(-d^2 / 2 s^2) form); a row counts
    when its centre lies inside the scan and its height exceeds ``min_height`` (0.15). center = the median of the row
    centres, spread = 1.4826 x their median absolute deviation (NaN with one row), center_err = spread / sqrt(rows)
    (the rows are different lengths, so their scatter, not the fit errors, is the error). The row centres are in
    ``_centres`` (NaN for a row that does not count)."""
    rule = "N = 1 map"
    try:
        xx = np.asarray(x, float).ravel()
        s = np.atleast_2d(np.asarray(success, float))
    except (TypeError, ValueError):
        return failed(N1MapFit, rule, "x or success is not numeric")
    if s.ndim != 2 or s.shape[1] != xx.size:
        return failed(N1MapFit, rule, f"success has shape {s.shape}, need (rows, {xx.size})")
    lo, hi = float(xx.min()), float(xx.max())
    cs = np.full(s.shape[0], np.nan)
    for k, row in enumerate(s):
        x1, y1, why = finite_xy(xx, row, min_points=5)
        if why:
            continue
        start = dict(offset=float(y1.min()), height=float(np.ptp(y1)), center=float(x1[np.argmax(y1)]),
                     sigma=0.4 * np.sqrt(2))
        fit, _ = fit_model("gaussian", x1, y1, [start])
        if fit is not None and x1[0] < fit.values["center"] < x1[-1] and fit.values["height"] > min_height:
            cs[k] = fit.values["center"]
    good = cs[np.isfinite(cs)]
    base = dict(rows=int(s.shape[0]), rows_fit=int(good.size), lo=lo, hi=hi, _centres=cs)
    if good.size == 0:
        return failed(N1MapFit, rule, f"no row of the map has a peak inside the scan (height > {min_height})", **base)
    c = float(np.median(good))
    spread = float(1.4826 * np.median(np.abs(good - c))) if good.size > 1 else np.nan
    out = failed(N1MapFit, rule, "", **base)
    out.update(ok=True, center=c, spread=spread, center_err=spread / np.sqrt(good.size), n_points=int(s.size),
               snr=np.nan, chi2_red=np.nan)
    return out


def check_n1_map(fit: dict, *, min_rows=3, max_spread=0.05) -> str:
    """The check of an N = 1 map (autocal ``_n1_eval``): at least ``min_rows`` (3) rows with a peak, and the rows
    agree: spread < ``max_spread`` (50 kHz)."""
    n, s = fit["rows_fit"], fit["spread"]
    return checks([
        (n >= min_rows, f"only {n} of {fit['rows']} length rows fit", Q.NOISE),
        (s < max_spread, f"rows disagree (spread {1e3 * s:.0f} kHz)", Q.SHAPE),
    ])


