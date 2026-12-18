"""Fit-quality checks for the calibration steps.

The notebooks write every fitted value into the config without a check. These
functions decide whether a fit is good enough to apply. Each returns
``(ok, info)``: ``info`` is a plain dict (JSON-safe) with the numbers the
decision used, so the run record shows why a step passed or failed.

The checks are deliberately model-light: the fit value must lie inside the
scanned window (not at an edge), the fitted feature must stand out from the
fit residuals (signal-to-noise), and for oscillations the fitted frequency must
be one the scan can resolve. Thresholds are arguments with defaults that pass
the clean scans of the notebooks and reject a fit to noise.
"""
import numpy as np

from fitting.fitting import decaysin, expfunc, gaussianfunc, lorfunc


def _plain(d):
    return {k: (float(v) if isinstance(v, (np.floating, np.integer, int, float)) else v) for k, v in d.items()}


def _snr(y, yfit, amp):
    """|feature amplitude| / std of the fit residuals; 0 for flat data (no feature to fit)."""
    y = np.asarray(y, float)
    if not np.all(np.isfinite(y)) or np.ptp(y) == 0:
        return 0.0
    res = np.std(y - np.asarray(yfit, float))
    return float(min(abs(amp), np.ptp(y)) / max(res, 1e-12 * np.ptp(y)))


def inside(x0, lo, hi, margin=0.1):
    """x0 in [lo, hi] with `margin` (fraction of the span) kept free at both ends."""
    lo, hi = min(lo, hi), max(lo, hi)
    m = margin * (hi - lo)
    return bool(np.isfinite(x0) and lo + m <= x0 <= hi - m)


def lorentzian(x, y, p, min_snr=5.0, max_width_frac=0.25, margin=0.05):
    """Spectroscopy peak/dip: p = [y0, yscale, x0, xscale] (fitting.fitlor)."""
    x = np.asarray(x, float)
    if p is None or not np.all(np.isfinite(p)):
        return False, dict(reason='no fit')
    y0, ys, x0, w = [float(v) for v in p]
    span = float(x.max() - x.min())
    snr = _snr(y, lorfunc(x, *p), ys)
    info = dict(x0=x0, width=abs(w), snr=snr, lo=float(x.min()), hi=float(x.max()))
    ok = inside(x0, x.min(), x.max(), margin) and snr >= min_snr and 0 < abs(w) <= max_width_frac * span
    if not ok:
        info['reason'] = ('center at the edge' if not inside(x0, x.min(), x.max(), margin) else
                          'low signal-to-noise' if snr < min_snr else 'width out of range')
    return bool(ok), _plain(info)


def r_squared(y, yfit):
    y = np.asarray(y, float)
    tot = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - np.asarray(yfit, float)) ** 2) / tot) if tot > 0 else 0.0


def gaussian(x, y, p, min_amp=0.3, min_snr=4.0, min_r2=0.9, margin=0.1):
    """Error-amplification product peak: p = [y0, yscale, x0, sigma] (fitting.fitgaussian), y normalised to max 1.
    min_r2: the fit must explain the pattern (10-19: clean ladder scans R^2 0.98-1.00; an e0-f0 scan at a wrong gain,
    broad with a second rise at the edge, R^2 0.71, and a three-point gain peak on a noisy baseline 0.79)."""
    x = np.asarray(x, float)
    if p is None or not np.all(np.isfinite(p)):
        return False, dict(reason='no fit')
    y0, ys, x0, sig = [float(v) for v in p]
    span = float(x.max() - x.min())
    yfit = gaussianfunc(x, *p)
    snr, r2 = _snr(y, yfit, ys), r_squared(y, yfit)
    info = dict(x0=x0, amp=ys, sigma=abs(sig), snr=snr, r2=r2, lo=float(x.min()), hi=float(x.max()))
    ok = (inside(x0, x.min(), x.max(), margin) and ys >= min_amp and snr >= min_snr and r2 >= min_r2
          and 0.01 * span < abs(sig) < 0.6 * span)
    if not ok:
        info['reason'] = ('center at the edge' if not inside(x0, x.min(), x.max(), margin) else
                          'low contrast' if ys < min_amp else 'low signal-to-noise' if snr < min_snr else
                          f'the fit does not describe the pattern (R^2 {r2:.2f} < {min_r2})' if r2 < min_r2 else 'width out of range')
        # clean peak, only too close to the edge (centre still inside the scan): the step may move the window
        info['edge_only'] = bool(x.min() < x0 < x.max() and ys >= min_amp and snr >= min_snr and r2 >= min_r2
                                 and 0.01 * span < abs(sig) < 0.6 * span)
    return bool(ok), _plain(info)


def ramsey(t, y, p, ramsey_freq, cov=None, min_snr=2.5, band=(0.25, 1.75), max_freq_err=0.15):
    """Ramsey fringe: p = [yscale, freq, phase_deg, decay, y0, x0] (fitting.decaysin). The fitted frequency must lie
    within `band` x ramsey_freq (outside it the sign of the detuning is ambiguous or the fringe is not resolved), and
    its fit error (from cov) must be below max_freq_err x ramsey_freq: that error is the error of the applied
    correction. The signal-to-noise floor only rejects a fit to noise (10-19: a clean EF fringe decaying over the
    scan had start amplitude / residual 3.4)."""
    t = np.asarray(t, float)
    if p is None or not np.all(np.isfinite(p)):
        return False, dict(reason='no fit')
    p = [float(v) for v in p]
    snr = _snr(y, decaysin(t, *p), p[0])
    f = abs(p[1])
    ferr = float(np.sqrt(np.asarray(cov, float)[1, 1])) if cov is not None and np.ndim(cov) == 2 else float('nan')
    info = dict(freq=f, freq_err=ferr, ramsey_freq=float(ramsey_freq), decay=abs(p[3]), snr=snr)
    in_band = band[0] * ramsey_freq <= f <= band[1] * ramsey_freq
    err_ok = cov is None or (np.isfinite(ferr) and ferr < max_freq_err * ramsey_freq)
    ok = in_band and snr >= min_snr and err_ok and abs(p[3]) > 2 * (t[1] - t[0])
    if not ok:
        info['reason'] = ('fringe frequency out of band (detuning too large)' if not in_band
                          else 'low signal-to-noise' if snr < min_snr
                          else f'frequency fit error {ferr:.3g} MHz too large' if not err_ok else 'decays within two points')
    return bool(ok), _plain(info)


def rabi(x, y, p, pi_value, min_snr=4.0, margin=0.03):
    """Amplitude / length Rabi: p = [yscale, freq, phase_deg, decay, y0, (x0)]; the pi value must lie inside the scan."""
    x = np.asarray(x, float)
    if p is None or not np.all(np.isfinite(p)) or pi_value is None or not np.isfinite(pi_value):
        return False, dict(reason='no fit')
    p = [float(v) for v in p]
    pp = p if len(p) == 6 else p + [float(x[0])]
    snr = _snr(y, decaysin(x, *pp), p[0])
    info = dict(pi=float(pi_value), snr=snr, lo=float(x.min()), hi=float(x.max()))
    ok = inside(pi_value, x.min(), x.max(), margin) and snr >= min_snr
    if not ok:
        info['reason'] = 'pi value outside the scan' if not inside(pi_value, x.min(), x.max(), margin) else 'low signal-to-noise'
    return bool(ok), _plain(info)


def swap_rabi(x, y, p, pi_value, min_snr=4.0, min_pts_per_period=6):
    """Storage swap length Rabi: rabi() plus two checks a swap must pass (12-13, 0.40 mA M1-S6 cc75h: a fast
    full-contrast oscillation, undersampled by the 0.05 us step and starting low, was fitted as pi 0.123 us and written).
    The curve starts at the photon-in-M1 level (the first points above the mean), and one period holds at least
    min_pts_per_period scan points."""
    ok, info = rabi(x, y, p, pi_value, min_snr=min_snr)
    if info.get('reason') == 'no fit':
        return ok, info
    x, y = np.asarray(x, float), np.asarray(y, float)
    step = float(np.median(np.diff(x)))
    period = 2 * float(pi_value)
    start_high = float(np.mean(y[:3])) > float(np.mean(y))
    info.update(period=period, pts_per_period=period / step, start_high=start_high)
    if ok and not start_high:
        ok, info['reason'] = False, 'curve does not start at the photon-in-M1 level (not a swap from M1)'
    elif ok and period / step < min_pts_per_period:
        ok, info['reason'] = False, f'oscillation too fast for the scan step ({period / step:.1f} points per period)'
    return bool(ok), _plain(info)


def ea_baseline(prod, max_median=0.5):
    """An error-amplification frequency scan that holds a swap resonance has a narrow product peak over a low
    baseline (off resonance the rows lose the photon). Rows bright everywhere mean the swap does nothing in the
    window: an even pulse number then also returns the photon (12-13, 0.40 mA M1-S5 cf5hb: product median 0.7, a fit
    with R^2 0.14 passed through the symmetry fallback and was written). Returns (ok, median)."""
    med = float(np.median(np.asarray(prod, float)))
    return med < max_median, med


def decay(t, y, p, min_snr=4.0, span_frac=(0.05, 3.0)):
    """T1: p = [y0, yscale, x0, decay] (fitting.expfunc); the decay time must be resolved by the scan."""
    t = np.asarray(t, float)
    if p is None or not np.all(np.isfinite(p)):
        return False, dict(reason='no fit')
    p = [float(v) for v in p]
    snr = _snr(y, expfunc(t, *p), p[1])
    span = float(t.max() - t.min())
    info = dict(T=abs(p[3]), snr=snr, span=span)
    ok = span_frac[0] * span <= abs(p[3]) <= span_frac[1] * span and snr >= min_snr
    if not ok:
        info['reason'] = 'decay time not resolved by the scan' if snr >= min_snr else 'low signal-to-noise'
    return bool(ok), _plain(info)


def jump(new, old, max_abs=None, max_rel=None):
    """The change from the old value is within the limit (a large jump means a wrong line or a wrong fit)."""
    d = float(new) - float(old)
    ok = (max_abs is None or abs(d) <= max_abs) and (max_rel is None or old == 0 or abs(d / float(old)) <= max_rel)
    info = dict(old=float(old), new=float(new), change=d)
    if not ok:
        info['reason'] = f'change {d:+.6g} larger than the limit ({max_abs if max_abs is not None else str(max_rel * 100) + " %"})'
    return bool(ok), info


def both(*checks):
    """Combine (ok, info) pairs: ok if all are; infos merged, first failure reason kept."""
    ok, info = True, {}
    for c_ok, c_info in checks:
        reason = c_info.get('reason')
        info.update({k: v for k, v in c_info.items() if k != 'reason'})
        if not c_ok and ok:
            ok, info['reason'] = False, reason
    return ok, info
