"""Energy decay (T1) of the qubit or of a cavity mode: fit and trust rule. One estimator for ``T1Experiment`` and
``CavityModeT1Experiment``.

Models (t and T1 in us):
  'exp'     y = offset + amp exp(-t / T1)          (qubit T1; cavity T1 with the 'map' readout)
  'parity'  y = offset + amp (1 - 2 exp(-t / T1))^fock
            (cavity T1 with the parity readout: P0 - P1 + P2 - ... for pure decay from |fock>, rate k / T1 from |k>)
Three parameters: the old qubit fit (``fitting.fitting.fitexp``) also had a time offset, which only rescales amp, so
its amp and offset errors were not defined. Start values: offset from the last tenth of the trace, T1 a third of the
scan (for 'parity', fock 2, from the position of the extreme); T1 bounded to [span / 1000, 100 span].

ok needs (guan's autocal rule ``_checks.decay``, which passed the device's T1 runs, plus a relative error):
  a converged fit (finite parameters and a finite error of T1);
  T1 resolved by the scan: ``span_frac`` (0.05 to 3) x the scan length, and more than two steps;
  snr = |amp| / rms of the fit residuals >= ``min_snr`` (4);
  T1_err / T1 <= ``max_rel_err`` (0.25; autocal had no error check, and 0.5 let a trace that had hardly started to
  decay pass: true T1 10 x the scan, fitted 300 +- 135 us).

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting.quality import NAN, finite_xy, first_failure, snr, std_err

KEYS = ("T1", "T1_err", "amp", "amp_err", "offset", "offset_err", "snr", "span")
MODELS = ("exp", "parity")


def exp_decay(t, offset, amp, t1):
    """offset + amp * exp(-t/t1) (three parameters, no degenerate time shift)."""
    return offset + amp * np.exp(-np.asarray(t, float) / t1)


def parity_decay(t, offset, amp, t1, fock=1):
    """Parity signal of |fock> after a wait t for pure decay: offset + amp * (1 - 2 exp(-t/t1)) ** fock."""
    return offset + amp * (1 - 2 * np.exp(-np.asarray(t, float) / t1)) ** fock


def decay_curve(t, p, model="exp", fock=1):
    """The fitted curve at t for the parameters p = (offset, amp, T1)."""
    return exp_decay(t, *p) if model == "exp" else parity_decay(t, *p, fock=fock)


def _fail(reason, **extra):
    out = dict(ok=False, reason=reason, rule="T1", model="", fock=0, **{k: NAN for k in KEYS}, _p=None, _cov=None)
    out.update(extra)
    return out


def fit_t1(t, y, *, model="exp", fock=1, drop_last=False, min_snr=4.0, span_frac=(0.05, 3.0), max_rel_err=0.25):
    """T1 fit and trust rule (module doc). drop_last: leave out the last point (the old qubit T1 fit did). Returns a
    flat dict: ok, reason, rule, model, fock, T1, T1_err, amp, amp_err, offset, offset_err, snr, span, and _p, _cov
    ((offset, amp, T1) and their covariance, for ``decay_curve``)."""
    from scipy.optimize import curve_fit

    if model not in MODELS:
        return _fail(f"model = {model!r}: use one of {MODELS}")
    if model == "parity" and fock not in (1, 2):
        return _fail(f"fock = {fock}: the parity model is for fock 1 or 2")
    x, yy, why = finite_xy(t, y, min_points=6)
    if why:
        return _fail(why, model=model, fock=int(fock))
    if drop_last:
        x, yy = x[:-1], yy[:-1]
    span = max(float(x.max() - x.min()), 1e-9)
    y_end = float(np.mean(yy[-max(1, len(yy) // 10):]))
    if model == "exp":
        f, p0 = exp_decay, [y_end, float(yy[0]) - y_end, span / 3]
    elif fock == 1:
        # fock 1 goes from offset - amp to offset + amp
        f, p0 = (lambda tt, o, a, t1: parity_decay(tt, o, a, t1, 1)), [(float(yy[0]) + y_end) / 2,
                                                                      (y_end - float(yy[0])) / 2, span / 3]
    else:
        # fock 2 starts and ends at offset + amp, with the extreme (offset) at t = T1 ln 2
        k = int(np.argmax(np.abs(yy - y_end)))
        f, p0 = (lambda tt, o, a, t1: parity_decay(tt, o, a, t1, 2)), [float(yy[k]), y_end - float(yy[k]),
                                                                      max(float(x[k]), span / 50) / np.log(2)]
    try:
        p, cov = curve_fit(f, x, yy, p0=p0, bounds=([-np.inf, -np.inf, span / 1e3], [np.inf, np.inf, span * 1e2]),
                           maxfev=20000)
        p, cov = np.asarray(p, float), np.asarray(cov, float)
    except Exception as e:     # noqa: BLE001 - an estimator reports, it does not raise
        return _fail(f"fit failed: {type(e).__name__}: {e}", model=model, fock=int(fock), span=span)
    if not np.all(np.isfinite(p)):
        return _fail("fit did not converge", model=model, fock=int(fock), span=span, _p=p, _cov=cov)
    off, amp, t1 = (float(v) for v in p)
    s = snr(yy, f(x, *p), amp)
    t1_err = std_err(cov, 2)
    step = float(np.median(np.abs(np.diff(x))))
    out = dict(ok=False, reason="", rule="T1", model=model, fock=int(fock), T1=t1, T1_err=t1_err, amp=amp,
               amp_err=std_err(cov, 1), offset=off, offset_err=std_err(cov, 0), snr=s, span=span, _p=p, _cov=cov)
    out["reason"] = first_failure([
        (np.isfinite(t1_err), "fit did not converge (no error on T1)"),
        (t1 >= span_frac[0] * span and t1 > 2 * step,
         f"T1 = {t1:.3g} us too short for the scan (span {span:.3g} us, step {step:.3g} us)"),
        (t1 <= span_frac[1] * span, f"T1 = {t1:.3g} us > {span_frac[1]} x the scan ({span:.3g} us): not resolved"),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}"),
        (t1_err <= max_rel_err * t1, f"T1 error {t1_err:.3g} us > {max_rel_err:.0%} of T1"),
    ])
    out["ok"] = not out["reason"]
    return out
