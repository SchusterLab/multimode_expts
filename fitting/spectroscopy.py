"""Spectroscopy line: centre, width and the trust rule of the fit.

``fit_lorentzian(f, y)``: one Lorentzian peak or dip, y = y0 + A / (1 + (f - f0)^2 / w^2) (``fitting.fitting.lorfunc``;
w is the half width at half maximum). For the qubit pulse-probe spectroscopies (``PulseProbeSpectroscopyExperiment``,
``PulseProbeF0g1SpectroscopyExperiment``). Start values: y0 from the median, f0 at the largest |y - y0|, A signed
(a dip has A < 0), w five steps. The first and last points are left out (``drop_ends``), as the Experiments always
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
  the error of the centre below the width.

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

from fitting import fitting as fitter
from fitting.quality import NAN, finite_xy, first_failure, inside, snr, std_err

KEYS = ("f0", "f0_err", "width", "width_err", "height", "offset", "snr", "lo", "hi", "step")


def _fail(reason, rule, **extra):
    out = dict(ok=False, reason=reason, rule=rule, **{k: NAN for k in KEYS}, _p=None, _cov=None)
    out.update(extra)
    return out


def _line_checks(f0, f0_err, width, s, lo, hi, step, *, min_snr, margin, min_width_steps, max_width_frac):
    span = hi - lo
    return first_failure([
        (np.isfinite(f0_err), "fit did not converge (no error on the centre)"),
        (inside(f0, lo, hi, margin), f"centre {f0:.6g} at the edge of the scan [{lo:.6g}, {hi:.6g}] (margin {margin:.0%})"),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}"),
        (min_width_steps * step <= width <= max_width_frac * span,
         f"width {width:.3g} outside [{min_width_steps} step, {max_width_frac} x scan] = "
         f"[{min_width_steps * step:.3g}, {max_width_frac * span:.3g}]"),
        (f0_err < width, f"centre error {f0_err:.3g} >= width {width:.3g}"),
    ])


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
    y0 = float(np.median(yy))
    k = int(np.argmax(np.abs(yy - y0)))
    p0 = [y0, float(yy[k] - y0), float(x[k]), 5 * step]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            p, cov = fitter.fitlor(x, yy, fitparams=p0)
        p, cov = np.asarray(p, float), np.asarray(cov, float)
    except Exception as e:     # noqa: BLE001
        return _fail(f"fit failed: {type(e).__name__}: {e}", rule, lo=lo, hi=hi, step=step)
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(cov)):
        return _fail("fit did not converge", rule, lo=lo, hi=hi, step=step, _p=p, _cov=cov)
    off, height, f0, w = (float(v) for v in p)
    w = abs(w)
    s = snr(yy, fitter.lorfunc(x, *p), height)
    f0_err = std_err(cov, 2)
    out = dict(ok=False, reason="", rule=rule, f0=f0, f0_err=f0_err, width=w, width_err=std_err(cov, 3),
               height=height, offset=off, snr=s, lo=lo, hi=hi, step=step, _p=p, _cov=cov)
    out["reason"] = _line_checks(f0, f0_err, w, s, lo, hi, step, min_snr=min_snr, margin=margin,
                                 min_width_steps=min_width_steps, max_width_frac=max_width_frac)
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
    out["reason"] = _line_checks(f0, f0_err, kappa, s, lo, hi, step, min_snr=min_snr, margin=margin,
                                 min_width_steps=min_width_steps, max_width_frac=max_width_frac)
    out["ok"] = not out["reason"]
    return out
