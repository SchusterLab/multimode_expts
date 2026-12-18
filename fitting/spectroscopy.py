"""Spectroscopy line: centre, width and the check of the fit.

``fit_lorentzian(f, y)``: one Lorentzian peak or dip, y = offset + height / (1 + (f - f0)^2 / width^2) (width is the
half width at half maximum; ``fitting.models.lorentzian``). For the qubit pulse-probe spectroscopies
(``PulseProbeSpectroscopyExperiment``, ``PulseProbeF0g1SpectroscopyExperiment``) and the spectroscopy steps of
autocal. Several starts, the lowest residual wins: offset from the median, f0 at the largest |y - median| of the raw
data and of its 3-point running median, height signed (a dip has height < 0), width 1, 4 and 15 steps; plus the two
starts of autocal's old ``fit_line`` (the lab's ``fitlor`` guess, and the strongest smoothed point with a width of 3
steps). The first and last points are left out (``drop_ends``), as the Experiments always did.

``fit_resonator(f, amps)``: the readout resonator (``ResonatorSpectroscopyExperiment``): the hanger fit of |S21| with
a slope (``fitting.models.hanger``) on the amplitude, from several start values (the lowest residual wins), with f0
as the centre and kappa = f0 (1/Qi + 1/Qe) as the full width (``width``; its error from the covariance).

``check_line(fit, x, y)`` (guan's autocal rule ``lorentzian``, which passed the device's qubit spectroscopies):
  the centre inside the scan with ``margin`` (5 %) free at both ends: a line at the edge may be another line or
  half of one;
  snr = |feature height| / rms of the fit residuals >= ``min_snr`` (5);
  width between ``min_width_steps`` (0.5) steps and ``max_width_frac`` (0.25 for the Lorentzian HWHM, 0.5 for the
  full width kappa of the hanger) of the scan: narrower is one noisy point, wider is a background slope;
  the error of the centre below the width;
  with ``feature`` (added 2026-12-14) the fitted line lies on the visible feature: every significant extremum of
  the fitted curve (a local extremum of its deviation from its own far-off baseline, at least 20 % of the largest
  one; one for a Lorentzian, the dip and the peak for an asymmetric hanger) lies inside the scan with the same
  margin, and the largest deviation of the data from that baseline (3-point running mean: lowers single-point
  noise, keeps a line one or two points wide) lies within one full width plus one step of a model extremum. The
  centre test alone is not enough for a hanger: its f0 sits between the dip and the peak, so a scan that holds only
  the dip gives an extrapolated f0 inside the scan (12-11 run cx2tv: dip at 749.81 MHz in the scan, peak at
  750.57 MHz beyond its end, f0 750.07 MHz).
``LORENTZIAN_TRUST`` / ``RESONATOR_TRUST`` are the limits of the Experiments' trust rules; ``AUTOCAL`` the limits of
autocal's spectroscopy steps (no lower width limit, no unresolved-line path, no visible-feature test, as autocal
had).

Unresolved line (Lorentzian only, ``unresolved``; 2026-12-14, guan): a fitted half width below ``min_width_steps``
steps is a line narrower than the scan step. Its shape is not measured, but its centre can be: then the centre
decides. ok needs the same centre, snr and visible-feature checks, a centre error below half a step, and at least 2
scan points near the centre (within one step plus one full width) that stand out from the median by >= 3 x the
white noise (``line_points``). One point, however deep, cannot be told from a glitch (12-12 cv4th: no point beyond
2.1 sigma; the real line of c4cxy / cmfj3 holds 3 points at 9-19 sigma). The result then has width_resolved False,
width = the upper bound (half a step; the fit's value is width_fit) and a note "width not resolved". Not for the
hanger: a readout resonator is never narrower than the step, and its broad line makes a glitch's neighbours stand
out too.

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import quality as Q
from fitting.contract import NAN, Estimate, curve, failed, finite_xy, fit_model, from_fit
from fitting.quality import first_failure, inside, noise_sigma

LORENTZIAN_TRUST = dict(min_snr=5.0, margin=0.05, min_width_steps=0.5, max_width_frac=0.25, feature=True,
                        unresolved=True)
RESONATOR_TRUST = dict(min_snr=5.0, margin=0.05, min_width_steps=0.5, max_width_frac=0.5, feature=True,
                       unresolved=False)
AUTOCAL = dict(min_snr=5.0, margin=0.05, min_width_steps=0.0, max_width_frac=0.25, feature=False, unresolved=False)


class LineFit(Estimate, total=False):
    f0: float
    f0_err: float
    width: float
    width_err: float
    height: float
    height_err: float
    offset: float
    offset_err: float
    lo: float
    hi: float
    step: float
    width_full: float
    note: str


class ResonatorFit(LineFit, total=False):
    Qi: float
    Qi_err: float
    Qe: float
    Qe_err: float
    phi: float
    phi_err: float
    scale: float
    scale_err: float
    a0: float
    a0_err: float
    slope: float
    slope_err: float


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
    out = [(ext.size > 0, "the fitted curve has no extremum (no line)", Q.NOISE)]
    if ext.size:
        outside = [e for e in ext if not inside(e, lo, hi, margin)]
        out.append((not outside, f"part of the line is outside the scan: model extremum at {outside[0]:.6g} "
                                 f"beyond [{lo:.6g}, {hi:.6g}] (margin {margin:.0%})" if outside else "", Q.EDGE))
        dist = float(np.min(np.abs(ext - f_data)))
        out.append((dist <= abs(width_full) + step, f"the fit is not on the visible feature: largest deviation of the "
                    f"data at {f_data:.6g}, nearest model extremum {dist:.3g} away (> full width + step)", Q.NOISE))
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
    if resolved:
        shape = [(min_width_steps * step <= width <= max_width_frac * span and width > 0,
                  f"width {width:.3g} outside [{min_width_steps} step, {max_width_frac} x scan] = "
                  f"[{min_width_steps * step:.3g}, {max_width_frac * span:.3g}]", Q.SHAPE),
                 (f0_err < width, f"centre error {f0_err:.3g} >= width {width:.3g}", Q.NOISE)]
    else:
        shape = [(width <= max_width_frac * span,
                  f"width {width:.3g} above {max_width_frac} x scan = {max_width_frac * span:.3g}", Q.SHAPE),
                 (points >= min_points, f"width not resolved and only {points} point(s) of the line stand out from the "
                                        f"noise (need {min_points}): one point cannot be told from a glitch", Q.NOISE),
                 (f0_err < 0.5 * step, f"width not resolved and centre error {f0_err:.3g} >= half a step", Q.NOISE)]
    return first_failure(list(features) + [
        (inside(f0, lo, hi, margin), f"centre {f0:.6g} at the edge of the scan [{lo:.6g}, {hi:.6g}] (margin {margin:.0%})", Q.EDGE),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}", Q.NOISE),
    ] + shape), resolved


def _lorentzian_starts(x, y, step):
    """Start values (module doc)."""
    med = float(np.median(y))
    ys = np.median(np.vstack([np.roll(y, -1), y, np.roll(y, 1)]), axis=0)
    ys[0], ys[-1] = y[0], y[-1]
    ks = sorted({int(np.argmax(np.abs(y - med))), int(np.argmax(np.abs(ys - med)))})
    starts = [dict(offset=med, height=float(y[k] - med), f0=float(x[k]), width=kw * step) for k in ks for kw in (1, 4, 15)]
    # autocal's fit_line: the lab's fitlor guess, and the strongest smoothed point with 3 steps
    y0 = (float(y[0]) + float(y[-1])) / 2
    starts.append(dict(offset=y0, height=float(np.ptp(y)), f0=float(x[int(np.argmax(np.abs(y - y0)))]),
                       width=float(np.ptp(x)) / 10))
    i = int(np.argmax(np.abs(ys - med)))
    starts.append(dict(offset=med, height=float(ys[i] - med), f0=float(x[i]), width=3 * step))
    return starts


def fit_lorentzian(f, y, *, drop_ends=True) -> LineFit:
    """Lorentzian line fit (module doc). Keys: f0, width (HWHM, > 0), height (< 0 for a dip), offset, their errors,
    width_full (2 width), lo, hi, step (of the fitted points). ok: a fit converged with a finite centre error."""
    rule = "Lorentzian line"
    x, yy, why = finite_xy(f, y, min_points=8)
    if why:
        return failed(LineFit, rule, why)
    if drop_ends:
        x, yy = x[1:-1], yy[1:-1]
    lo, hi = float(x.min()), float(x.max())
    step = float(np.median(np.abs(np.diff(x))))
    fit, why = fit_model("lorentzian", x, yy, _lorentzian_starts(x, yy, step))
    if fit is None:
        return failed(LineFit, rule, why, lo=lo, hi=hi, step=step)
    fit.values["width"] = abs(fit.values["width"])
    out = from_fit(LineFit, rule, fit, x, yy, amp=fit.values["height"], lo=lo, hi=hi, step=step,
                   width_full=2 * fit.values["width"])
    if not np.isfinite(out["f0_err"]):
        out.update(ok=False, reason="fit did not converge (no error on the centre)")
    return out


def _hanger_starts(x, y, step, extra=None):
    """Its own start (f0 at the scan centre) misses a line away from the centre (12-11 runs c657v, cnn9p): the
    starts put f0 at the largest deviation from the median, at the minimum and at the maximum, with a linewidth of 2
    and 8 steps and the hanger phase at 0 and +-0.5 rad. extra: one more start (a dict)."""
    med = float(np.median(y))
    f0s = {float(x[int(np.argmax(np.abs(y - med)))]), float(x[int(np.argmin(y))]), float(x[int(np.argmax(y))])}
    starts = [dict(f0=f0, Qi=10 * f0 / (kw * step), Qe=1.1 * f0 / (kw * step), phi=phi, scale=float(np.ptp(y)), a0=med,
                   slope=0.0) for f0 in sorted(f0s) for kw in (2, 8) for phi in (0.0, 0.5, -0.5)]
    if extra is not None:
        starts.append(dict(extra))
    return starts


def fit_resonator(f, amps, *, start: dict | None = None, drop_ends=True) -> ResonatorFit:
    """Hanger fit of the readout resonator amplitude (module doc). Keys: f0, width (kappa = f0 (1/Qi + 1/Qe), full
    width), width_full (the same), height (depth of the hanger feature, scale Q0/Qe), offset (a0), Qi, Qe, phi,
    scale, a0, slope and their errors, lo, hi, step. start: one more start {f0, Qi, Qe, phi, scale, a0, slope}."""
    rule = "resonator (hanger) line"
    x, yy, why = finite_xy(f, amps, min_points=8)
    if why:
        return failed(ResonatorFit, rule, why)
    if drop_ends:
        x, yy = x[1:-1], yy[1:-1]
    lo, hi = float(x.min()), float(x.max())
    step = float(np.median(np.abs(np.diff(x))))
    fit, why = fit_model("hanger", x, yy, _hanger_starts(x, yy, step, extra=start))
    if fit is None:
        return failed(ResonatorFit, rule, f"hanger fit failed from every start ({why})", lo=lo, hi=hi, step=step)
    v = fit.values
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = abs(v["f0"] * (1 / v["Qi"] + 1 / v["Qe"]))
        depth = abs(v["scale"] / (v["Qe"] * (1 / v["Qi"] + 1 / v["Qe"])))
    kappa_err = fit.propagate(lambda f0, Qi, Qe, **_: abs(f0 * (1 / Qi + 1 / Qe)))
    depth_err = fit.propagate(lambda scale, Qi, Qe, **_: abs(scale / (Qe * (1 / Qi + 1 / Qe))))
    out = from_fit(ResonatorFit, rule, fit, x, yy, amp=depth, lo=lo, hi=hi, step=step)
    out.update(width=kappa, width_err=kappa_err, width_full=kappa, height=depth, height_err=depth_err,
               offset=v["a0"], offset_err=fit.errors["a0"])
    if not np.isfinite(out["f0_err"]):
        out.update(ok=False, reason="fit did not converge (no error on the centre)")
    return out


def check_line(fit: dict, x, y, *, min_snr=5.0, margin=0.05, min_width_steps=0.5, max_width_frac=0.25, feature=True,
               unresolved=True, drop_ends=True) -> dict:
    """The check of a line fit (module doc) on the data it was fitted to (x, y before ``drop_ends``). -> dict
    with reason ('' when it passes) and the numbers it computed: feature_f (the data's largest deviation), extrema
    (of the model), line_points, width_resolved."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if drop_ends:
        x, y = x[1:-1], y[1:-1]
    f0, f0_err, w, wf = fit["f0"], fit["f0_err"], fit["width"], fit["width_full"]
    lo, hi, step = fit["lo"], fit["hi"], fit["step"]
    def model(u):
        return curve(fit, u)
    out = dict(reason="", feature_f=NAN, extrema=[], line_points=0, width_resolved=True)
    feats = []
    if feature:
        ext, _, f_data = line_features(x, y, model, wf)
        out.update(feature_f=f_data, extrema=[float(e) for e in ext])
        feats = _feature_checks(ext, f_data, wf, lo, hi, step, margin)
    pts = None
    if unresolved:
        pts = out["line_points"] = line_points(x, y, f0, step, wf)
    reason, resolved = _line_checks(f0, f0_err, w, fit["snr"], lo, hi, step, min_snr=min_snr, margin=margin,
                                    min_width_steps=min_width_steps, max_width_frac=max_width_frac,
                                    features=feats[:1], points=pts)
    out["width_resolved"] = bool(resolved)
    out["reason"] = reason or first_failure(feats[1:])
    return out


def _assess(r, x, y, limits, drop_ends):
    r["width_fit"], r["width_resolved"] = r.get("width", NAN), True
    if not r["ok"]:
        return r
    v = check_line(r, x, y, drop_ends=drop_ends, **limits)
    r.update(feature_f=v["feature_f"], line_points=v["line_points"], width_resolved=v["width_resolved"],
             _extrema=np.asarray(v["extrema"]))
    if not v["width_resolved"]:        # an unresolved line: width -> its upper bound, the fit's width kept
        bound = limits["min_width_steps"] * r["step"]
        r["width"], r["width_err"] = bound, NAN
        r["note"] = f"width not resolved: narrower than the scan step {r['step']:.3g}, width <= {bound:.3g}"
    if v["reason"]:
        r["ok"], r["reason"] = False, v["reason"]
    return r


def assess_lorentzian(f, y, *, drop_ends=True, **limits) -> LineFit:
    """fit_lorentzian and check_line with ``LORENTZIAN_TRUST`` (overridden by ``limits``): the trust rule of the
    pulse-probe spectroscopies. Adds feature_f, line_points, width_resolved, width_fit (the fit's width) and, for an
    unresolved line, the width bound and a note."""
    return _assess(fit_lorentzian(f, y, drop_ends=drop_ends), f, y, {**LORENTZIAN_TRUST, **limits}, drop_ends)


def assess_resonator(f, amps, *, start: dict | None = None, drop_ends=True, **limits) -> ResonatorFit:
    """fit_resonator and check_line with ``RESONATOR_TRUST``: the trust rule of ``ResonatorSpectroscopyExperiment``."""
    return _assess(fit_resonator(f, amps, start=start, drop_ends=drop_ends), f, amps, {**RESONATOR_TRUST, **limits},
                   drop_ends)
