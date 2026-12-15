"""Spectroscopy line: centre, width and the trust rule of the fit.

``fit_lorentzian(f, y)``: one Lorentzian peak or dip, y = y0 + A / (1 + (f - f0)^2 / w^2) (``fitting.fitting.lorfunc``;
w is the half width at half maximum). For the qubit pulse-probe spectroscopies (``PulseProbeSpectroscopyExperiment``,
``PulseProbeF0g1SpectroscopyExperiment``). Several starts, the lowest residual wins
(``_lorentzian_multistart``): y0 from the median, f0 at the largest |y - y0| of the raw data and of its 3-point
running median, A signed (a dip has A < 0), w 1, 4 and 15 steps. The first and last points are left out (``drop_ends``), as the Experiments always
did.

``fit_resonator(f, amps)``: the readout resonator (``ResonatorSpectroscopyExperiment``): the hanger fit the
Experiment always made (``fitting.fitting.fithanger``, |S21| with a slope) on the amplitude, now from several start
values (the lowest residual wins), with f0 as the centre and kappa = f0 (1/Qi + 1/Qe) as the full width. kappa is a
full width, so its upper limit is 0.5 of the scan (the same as 0.25 for the half width of the Lorentzian).

ok needs (guan's autocal rule ``_checks.lorentzian``, which passed the device's qubit spectroscopies):
  a converged fit (finite parameters and a finite error of the centre);
  the centre inside the scan with ``margin`` (5 %) free at both ends: a line at the edge may be another line or
  half of one;
  snr = |feature height| / rms of the fit residuals >= ``min_snr`` (5);
  width between ``min_width_steps`` (0.5) steps and ``max_width_frac`` (0.25) of the scan: narrower is one noisy
  point, wider is a background slope;
  the error of the centre below the width;
  the fitted line lies on the visible feature (added 2026-12-14): every significant extremum of the fitted curve (a
  local extremum of its deviation from its own far-off baseline, at least 20 % of the largest one; one for a
  Lorentzian, the dip and the peak for an asymmetric hanger) lies inside the scan with the same margin, and the
  largest deviation of the data from that baseline (3-point running mean: lowers single-point noise, keeps a line
  one or two points wide) lies within one full width plus one step of a model extremum. The centre test alone is not enough for a hanger: its f0 sits
  between the dip and the peak, so a scan that holds only the dip gives an extrapolated f0 inside the scan
  (12-11 run cx2tv: dip at 749.81 MHz in the scan, peak at 750.57 MHz beyond its end, f0 750.07 MHz).

Unresolved line (Lorentzian only; 2026-12-14, guan): a fitted half width below ``min_width_steps`` steps is a line
narrower than the scan step. Its shape is not measured, but its centre can be: then the centre decides. ok needs
the same centre, snr and visible-feature checks, a centre error below half a step, and at least 2 scan points
near the centre (within one step plus one full width) that stand out from the median by >= 3 x the white noise
(``line_points``). One point, however deep, cannot be told from a glitch (12-12 cv4th: no point beyond 2.1 sigma;
the real line of c4cxy / cmfj3 holds 3 points at 9-19 sigma). The result then has width_resolved False, width =
the upper bound (half a step; the fit's value is width_fit) and a note "width not resolved". Not for the hanger:
a readout resonator is never narrower than the step, and its broad line makes a glitch's neighbours stand out too.

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

from fitting import fitting as fitter
from fitting.quality import NAN, finite_xy, first_failure, inside, noise_sigma, snr, std_err

KEYS = ("f0", "f0_err", "width", "width_err", "height", "offset", "snr", "lo", "hi", "step", "feature_f", "width_fit",
        "width_resolved", "line_points")


def _fail(reason, rule, **extra):
    out = dict(ok=False, reason=reason, rule=rule, **{k: NAN for k in KEYS}, _p=None, _cov=None)
    out.update(extra)
    return out


def line_features(x, y, model, width_full, min_frac=0.2):
    """-> (model extrema positions, their deviations, data feature position) of a fitted line (module doc).
    model: f -> fitted curve. The baseline is the straight line through the model at both ends of the scan widened
    by max(3 full widths, 10 % of the scan) on each side."""
    from scipy.ndimage import uniform_filter1d

    lo, hi = float(x.min()), float(x.max())
    pad = max(3 * abs(width_full), 0.1 * (hi - lo)) if np.isfinite(width_full) else 0.1 * (hi - lo)
    xx = np.linspace(lo - pad, hi + pad, 20001)
    mm = np.asarray(model(xx), float)

    def base(u):
        return mm[0] + (mm[-1] - mm[0]) * (np.asarray(u, float) - xx[0]) / (xx[-1] - xx[0])

    dev = mm - base(xx)
    i = np.arange(1, xx.size - 1)
    loc = i[((dev[i] > dev[i - 1]) & (dev[i] >= dev[i + 1])) | ((dev[i] < dev[i - 1]) & (dev[i] <= dev[i + 1]))]
    if loc.size == 0 or not np.all(np.isfinite(dev)):
        return np.array([]), np.array([]), NAN
    big = loc[np.abs(dev[loc]) >= min_frac * np.max(np.abs(dev[loc]))]
    # 3-point running mean: lowers single-point noise, keeps a line one or two points wide (a running median would
    # remove it: 12-13 storage spectrum c9ced, 2 points deep at 879.0 MHz)
    dd = uniform_filter1d(np.asarray(y, float) - base(x), 3, mode="nearest")
    return xx[big], dev[big], float(x[int(np.argmax(np.abs(dd)))])


def _feature_checks(ext, f_data, width_full, lo, hi, step, margin):
    out = [(ext.size > 0, "the fitted curve has no extremum (no line)")]
    if ext.size:
        outside = [e for e in ext if not inside(e, lo, hi, margin)]
        out.append((not outside, f"part of the line is outside the scan: model extremum at {outside[0]:.6g} "
                                 f"beyond [{lo:.6g}, {hi:.6g}] (margin {margin:.0%})" if outside else ""))
        dist = float(np.min(np.abs(ext - f_data)))
        out.append((dist <= abs(width_full) + step, f"the fit is not on the visible feature: largest deviation of the "
                    f"data at {f_data:.6g}, nearest model extremum {dist:.3g} away (> full width + step)"))
    return out


def line_points(x, y, f0, step, width_full, nsig=3.0):
    """Number of scan points within one step plus one full width of f0 that stand out from the median of y by at
    least nsig x the white noise (``noise_sigma``), on the side of the point nearest f0 (a dip or a peak)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not (np.isfinite(f0) and x.size):
        return 0
    med, sig = float(np.median(y)), noise_sigma(y)
    if not (np.isfinite(sig) and sig > 0):
        return 0
    dev = (y - med) / sig
    near = np.abs(x - f0) <= step + (abs(width_full) if np.isfinite(width_full) else 0.0)
    side = np.sign(dev[int(np.argmin(np.abs(x - f0)))])
    return int(np.sum(near & (side * dev >= nsig))) if side != 0 else 0


def _line_checks(f0, f0_err, width, s, lo, hi, step, *, min_snr, margin, min_width_steps, max_width_frac,
                 features=(), points=None, min_points=2):
    """-> (reason, resolved). A width below min_width_steps x step is an unresolved line (12-14, guan): then the
    centre decides. It needs ``points`` (``line_points``) >= ``min_points`` instead of the width window, and a centre
    error below half a step instead of below the width."""
    span = hi - lo
    resolved = not (np.isfinite(width) and width < min_width_steps * step and points is not None)
    shape = [(width <= max_width_frac * span, f"width {width:.3g} above {max_width_frac} x scan = {max_width_frac * span:.3g}")]
    if resolved:
        shape = [(min_width_steps * step <= width <= max_width_frac * span,
                  f"width {width:.3g} outside [{min_width_steps} step, {max_width_frac} x scan] = "
                  f"[{min_width_steps * step:.3g}, {max_width_frac * span:.3g}]"),
                 (f0_err < width, f"centre error {f0_err:.3g} >= width {width:.3g}")]
    else:
        shape = [(points >= min_points, f"width not resolved and only {points} point(s) of the line stand out from the "
                                        f"noise (need {min_points}): one point cannot be told from a glitch"),
                 (f0_err < 0.5 * step, f"width not resolved and centre error {f0_err:.3g} >= half a step")]
    return first_failure(list(features) + [
        (np.isfinite(f0_err), "fit did not converge (no error on the centre)"),
        (inside(f0, lo, hi, margin), f"centre {f0:.6g} at the edge of the scan [{lo:.6g}, {hi:.6g}] (margin {margin:.0%})"),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}"),
    ] + shape), resolved


def _mark_unresolved(out, resolved, bound, step):
    """An ok-or-not result of an unresolved line: width -> the upper bound, the fit's width kept as width_fit."""
    out["width_fit"] = out["width"]
    out["width_resolved"] = bool(resolved)
    if not resolved:
        out["width"], out["width_err"] = bound, NAN
        out["note"] = f"width not resolved: narrower than the scan step {step:.3g}, width <= {bound:.3g}"


def _lorentzian_multistart(x, y, step):
    """fitlor from several starts; -> (p, cov, '') of the lowest residual sum among the converged fits, else
    (None, None, why). Starts: centre at the largest deviation from the median of the raw data and of the 3-point
    running median (a single outlier point takes the raw start: 12-12/13 storage spectra cty3y.2, cgr6j, where the
    real line is 10 points wide and 4 MHz away), each with a half width of 1, 4 and 15 steps."""
    med = float(np.median(y))
    ys = np.median(np.vstack([np.roll(y, -1), y, np.roll(y, 1)]), axis=0)
    ys[0], ys[-1] = y[0], y[-1]
    ks = {int(np.argmax(np.abs(y - med))), int(np.argmax(np.abs(ys - med)))}
    best, best_ssr, why = (None, None), np.inf, ""
    for k in sorted(ks):
        for kw in (1, 4, 15):
            p0 = [med, float(y[k] - med), float(x[k]), kw * step]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    p, cov = fitter.fitlor(x, y, fitparams=p0)
                p, cov = np.asarray(p, float), np.asarray(cov, float)
            except Exception as e:     # noqa: BLE001
                why = f"fit failed: {type(e).__name__}: {e}"
                continue
            if not (np.all(np.isfinite(p)) and np.all(np.isfinite(cov))):
                continue
            ssr = float(np.sum((fitter.lorfunc(x, *p) - y) ** 2))
            if ssr < best_ssr:
                best, best_ssr = (p, cov), ssr
    return best[0], best[1], why


def fit_lorentzian(f, y, *, drop_ends=True, min_snr=5.0, margin=0.05, min_width_steps=0.5, max_width_frac=0.25):
    """Lorentzian line fit and trust rule (module doc). Returns a flat dict: ok, reason, rule, f0, f0_err, width
    (HWHM), width_err, height (A, < 0 for a dip), offset, snr, lo, hi, step (of the fitted points), and _p, _cov
    ([y0, A, f0, w] for fitter.lorfunc and their covariance)."""
    rule = "Lorentzian line"
    x, yy, why = finite_xy(f, y, min_points=8)
    if why:
        return _fail(why, rule)
    if drop_ends:
        x, yy = x[1:-1], yy[1:-1]
    lo, hi = float(x.min()), float(x.max())
    step = float(np.median(np.abs(np.diff(x))))
    p, cov, err = _lorentzian_multistart(x, yy, step)
    if p is None:
        return _fail(err or "fit did not converge", rule, lo=lo, hi=hi, step=step)
    off, height, f0, w = (float(v) for v in p)
    w = abs(w)
    s = snr(yy, fitter.lorfunc(x, *p), height)
    f0_err = std_err(cov, 2)
    out = dict(ok=False, reason="", rule=rule, f0=f0, f0_err=f0_err, width=w, width_err=std_err(cov, 3),
               height=height, offset=off, snr=s, lo=lo, hi=hi, step=step, _p=p, _cov=cov)
    ext, _, f_data = line_features(x, yy, lambda u: fitter.lorfunc(u, *p), 2 * w)
    out["feature_f"] = f_data
    out["_extrema"] = ext
    feats = _feature_checks(ext, f_data, 2 * w, lo, hi, step, margin)
    out["line_points"] = line_points(x, yy, f0, step, 2 * w)
    out["reason"], resolved = _line_checks(f0, f0_err, w, s, lo, hi, step, min_snr=min_snr, margin=margin,
                                           min_width_steps=min_width_steps, max_width_frac=max_width_frac,
                                           features=feats[:1], points=out["line_points"])
    _mark_unresolved(out, resolved, min_width_steps * step, step)
    if not out["reason"]:
        out["reason"] = first_failure(feats[1:])
    out["ok"] = not out["reason"]
    return out


def _hanger_multistart(x, y, step, extra=None):
    """fithanger from several starts; -> (p, cov) of the lowest residual sum among the converged fits, or (None,
    None). Its own start (f0 at the scan centre) misses a line away from the centre (12-11 runs c657v, cnn9p): the
    starts here put f0 at the largest deviation from the median, at the minimum and at the maximum, with a
    linewidth of 2 and 8 steps and the hanger phase at 0 and +-0.5 rad. extra: one more start (7 values)."""
    med = float(np.median(y))
    f0s = {float(x[int(np.argmax(np.abs(y - med)))]), float(x[int(np.argmin(y))]), float(x[int(np.argmax(y))])}
    starts = [[f0, 10 * f0 / (kw * step), 1.1 * f0 / (kw * step), phi, float(np.ptp(y)), med, 0.0]
              for f0 in sorted(f0s) for kw in (2, 8) for phi in (0.0, 0.5, -0.5)]
    if extra is not None:
        starts.append(list(extra))
    best, best_ssr = (None, None), np.inf
    for p0 in starts:
        try:
            with contextlib.redirect_stdout(io.StringIO()):      # fithanger prints its start values
                p, cov = fitter.fithanger(x, y, fitparams=list(p0))
            p, cov = np.asarray(p, float), np.asarray(cov, float)
        except Exception:      # noqa: BLE001
            continue
        if p.size != 7 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(cov))):
            continue
        ssr = float(np.sum((fitter.hangerS21func_sloped(x, *p) - y) ** 2))
        if ssr < best_ssr:
            best, best_ssr = (p, cov), ssr
    return best


def fit_resonator(f, amps, *, fitparams=None, drop_ends=True, min_snr=5.0, margin=0.05, min_width_steps=0.5, max_width_frac=0.5):
    """Hanger fit of the readout resonator amplitude and trust rule (module doc). Returns a flat dict: ok, reason,
    rule, f0, f0_err, width (kappa = f0 (1/Qi + 1/Qe), full width), width_err (NaN), height (depth of the hanger
    feature, scale Q0/Qe), offset, snr, lo, hi, step, Qi, Qe, and _p, _cov ([f0, Qi, Qe, phi, scale, a0, slope]
    for fitter.hangerS21func_sloped and their covariance). fitparams: an extra start [f0, Qi, Qe, phi, scale, a0,
    slope] (None entries take fithanger's defaults)."""
    rule = "resonator (hanger) line"
    x, yy, why = finite_xy(f, amps, min_points=8)
    if why:
        return _fail(why, rule, Qi=NAN, Qe=NAN)
    if drop_ends:
        x, yy = x[1:-1], yy[1:-1]
    lo, hi = float(x.min()), float(x.max())
    step = float(np.median(np.abs(np.diff(x))))
    p, cov = _hanger_multistart(x, yy, step, extra=fitparams)
    if p is None:
        return _fail("hanger fit failed from every start", rule, lo=lo, hi=hi, step=step, Qi=NAN, Qe=NAN)
    if p.size != 7 or not np.all(np.isfinite(p)):
        return _fail("fit did not converge", rule, lo=lo, hi=hi, step=step, Qi=NAN, Qe=NAN, _p=p, _cov=cov)
    f0, qi, qe, phi, scale, a0, slope = (float(v) for v in p)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = abs(f0 * (1 / qi + 1 / qe))
        depth = abs(scale / (qe * (1 / qi + 1 / qe)))
    s = snr(yy, fitter.hangerS21func_sloped(x, *p), depth)
    f0_err = std_err(cov, 0)
    out = dict(ok=False, reason="", rule=rule, f0=f0, f0_err=f0_err, width=kappa, width_err=NAN, height=depth,
               offset=a0, snr=s, lo=lo, hi=hi, step=step, Qi=qi, Qe=qe, _p=p, _cov=cov)
    ext, _, f_data = line_features(x, yy, lambda u: fitter.hangerS21func_sloped(u, *p), kappa)
    out["feature_f"] = f_data
    out["_extrema"] = ext
    feats = _feature_checks(ext, f_data, kappa, lo, hi, step, margin)
    # no unresolved-line path here: a readout resonator is never narrower than the step, and the broad hanger next
    # to a glitch makes its neighbours stand out from the median too (12-11 cnn9p); the width window stays
    out["reason"], _ = _line_checks(f0, f0_err, kappa, s, lo, hi, step, min_snr=min_snr, margin=margin,
                                    min_width_steps=min_width_steps, max_width_frac=max_width_frac,
                                    features=feats[:1])
    out["width_resolved"] = True
    if not out["reason"]:
        out["reason"] = first_failure(feats[1:])
    out["ok"] = not out["reason"]
    return out
