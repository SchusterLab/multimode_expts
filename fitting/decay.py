"""Energy decay (T1) of the qubit or of a cavity mode: the one T1 model, its fit and its check. Used by
``T1Experiment``, ``CavityModeT1Experiment`` and autocal's qubit T1 steps.

Models (t and T1 in us; ``fitting.models``):
  'exp'     y = offset + amp exp(-t / T1)          (qubit T1; cavity T1 with the 'map' readout)
  'parity'  y = offset + amp (1 - 2 exp(-t / T1))^fock
            (cavity T1 with the parity readout: P0 - P1 + P2 - ... for pure decay from |fock>, rate k / T1 from |k>)
The offset is free. Three parameters: the old qubit fit (``fitexp``, also autocal's) had a time offset as well,
which only rescales amp, so its amp error was not defined; that fit is gone. Start values: offset from the last
tenth of the trace, T1 a third of the scan (for 'parity', fock 2, from the position of the extreme); T1 bounded to
[span / 1000, 100 span].

``check_t1`` (guan's autocal rule ``decay``, which passed the device's T1 runs, plus a relative error):
  T1 resolved by the scan: ``span_frac`` (0.05 to 3) x the scan length, and more than two steps;
  snr = |amp| / rms of the fit residuals >= ``min_snr`` (4);
  T1_err / T1 <= ``max_rel_err`` (0.25; autocal passes None: no error limit; 0.5 let a trace that had hardly
  started to decay pass: true T1 10 x the scan, fitted 300 +- 135 us).

``fit_t1_ef(t, y, T1_ge)``: the ef T1 with the decay of the e population it feeds (two exponentials, T1_ge fixed).

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import quality as Q
from fitting.contract import (
    Estimate,
    checks,
    failed,
    finite_xy,
    fit_model,
    from_fit,
    judge,
)

RULE = "T1"
MODELS = {"exp": "exp_decay", "parity": "parity_decay"}


class T1Fit(Estimate, total=False):
    T1: float
    T1_err: float
    amp: float
    amp_err: float
    offset: float
    offset_err: float
    fock: int
    span: float
    step: float


def fit_t1(t, y, *, model="exp", fock=1, drop_last=False) -> T1Fit:
    """T1 fit (module doc). model: 'exp' or 'parity' (fock 1 or 2). drop_last: leave out the last point (the qubit
    T1 Experiment does). ok: the fit converged with a finite error of T1."""
    if model not in MODELS:
        return failed(T1Fit, RULE, f"model = {model!r}: use one of {tuple(MODELS)}")
    if model == "parity" and fock not in (1, 2):
        return failed(T1Fit, RULE, f"fock = {fock}: the parity model is for fock 1 or 2")
    x, yy, why = finite_xy(t, y, min_points=6)
    if why:
        return failed(T1Fit, RULE, why, fock=int(fock))
    if drop_last:
        x, yy = x[:-1], yy[:-1]
    span = max(float(x.max() - x.min()), 1e-9)
    step = float(np.median(np.abs(np.diff(x))))
    y_end = float(np.mean(yy[-max(1, len(yy) // 10):]))
    if model == "exp":
        start = dict(offset=y_end, amp=float(yy[0]) - y_end, T1=span / 3)
    elif fock == 1:          # fock 1 goes from offset - amp to offset + amp
        start = dict(offset=(float(yy[0]) + y_end) / 2, amp=(y_end - float(yy[0])) / 2, T1=span / 3)
    else:                    # fock 2 starts and ends at offset + amp, with the extreme (offset) at t = T1 ln 2
        k = int(np.argmax(np.abs(yy - y_end)))
        start = dict(offset=float(yy[k]), amp=y_end - float(yy[k]), T1=max(float(x[k]), span / 50) / np.log(2))
    fixed = dict(fock=fock) if model == "parity" else {}
    fit, why = fit_model(MODELS[model], x, yy, [start], fixed=fixed, bounds=dict(T1=(span / 1e3, span * 1e2)))
    if fit is None:
        return failed(T1Fit, RULE, why, fock=int(fock), span=span, step=step)
    out = from_fit(T1Fit, RULE, fit, x, yy, amp=fit.values["amp"], fock=int(fock), span=span, step=step)
    out.pop("fock_err", None)
    if not np.isfinite(out["T1_err"]):
        out.update(ok=False, reason="fit did not converge (no error on T1)")
    return out


class T1efFit(T1Fit, total=False):
    amp_ge: float
    amp_ge_err: float
    T1_ge: float


def fit_t1_ef(t, y, T1_ge, *, drop_last=False) -> T1efFit:
    """The ef T1 from pi_ge pi_ef, wait t, pi_ge: two exponentials, y = offset + amp exp(-t / T1) + amp_ge
    exp(-t / T1_ge) (``fitting.models.exp_decay2``), T1_ge fixed (the qubit T1, ``q:qubit.T1``). The f population
    decays into e, which has its own readout level and decays to g with T1_ge, so one exponential mixes the two times
    with weights that depend on the readout axis (12-17, bf5 0.40 mA: 55-252 us on the same runs). Start: T1 from a
    log grid over [span / 100, 10 span] with the three amplitudes solved linearly at each point; T1 bounded to
    [span / 1000, 100 span]. y: the signal along one readout axis (the node takes the principal axis of the IQ
    trace, ``mmlab.qubit.signal``). ok: the fit converged with a finite error of T1. ``check_t1`` checks it."""
    rule = "T1 ef (two exponentials)"
    try:
        tge = float(T1_ge)
    except (TypeError, ValueError):
        return failed(T1efFit, rule, f"T1_ge = {T1_ge!r} is not a number")
    if not (np.isfinite(tge) and tge > 0):
        return failed(T1efFit, rule, f"T1_ge = {tge}: need a finite, positive qubit T1")
    x, yy, why = finite_xy(t, y, min_points=8)
    if why:
        return failed(T1efFit, rule, why, T1_ge=tge)
    if drop_last:
        x, yy = x[:-1], yy[:-1]
    span = max(float(x.max() - x.min()), 1e-9)
    step = float(np.median(np.abs(np.diff(x))))
    best = None
    for T in np.geomspace(span / 100, 10 * span, 60):
        A = np.column_stack([np.ones_like(x), np.exp(-x / T), np.exp(-x / tge)])
        coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
        ssr = float(np.sum((A @ coef - yy) ** 2))
        if best is None or ssr < best[0]:
            best = (ssr, T, coef)
    _, T0, (o0, a0, g0) = best
    fit, why = fit_model("exp_decay2", x, yy, [dict(offset=o0, amp=a0, T1=T0, amp_ge=g0)], fixed=dict(T1_ge=tge),
                         bounds=dict(T1=(span / 1e3, span * 1e2)))
    if fit is None:
        return failed(T1efFit, rule, why, T1_ge=tge, span=span, step=step)
    out = from_fit(T1efFit, rule, fit, x, yy, amp=fit.values["amp"], span=span, step=step)
    out.pop("T1_ge_err", None)
    if not np.isfinite(out["T1_err"]):
        out.update(ok=False, reason="fit did not converge (no error on T1)")
    return out


def check_t1(fit: dict, *, min_snr=4.0, span_frac=(0.05, 3.0), max_rel_err=0.25) -> str:
    """The trust check of a T1 fit (module doc): '' or the reason of the first failed test."""
    t1, err, span, step, s = fit["T1"], fit["T1_err"], fit["span"], fit["step"], fit["snr"]
    return checks([
        (t1 >= span_frac[0] * span and t1 > 2 * step,
         f"T1 = {t1:.3g} us too short for the scan (span {span:.3g} us, step {step:.3g} us): not resolved by the scan", Q.UNRESOLVED),
        (t1 <= span_frac[1] * span,
         f"T1 = {t1:.3g} us > {span_frac[1]} x the scan ({span:.3g} us): not resolved by the scan",
         Q.SCAN_TOO_SHORT),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}", Q.NOISE),
        (max_rel_err is None or err <= max_rel_err * t1, f"T1 error {err:.3g} us > {max_rel_err or 0:.0%} of T1",
         Q.SCAN_TOO_SHORT),
    ])


def assess_t1(t, y, *, model="exp", fock=1, drop_last=False, min_snr=4.0, span_frac=(0.05, 3.0),
              max_rel_err=0.25) -> T1Fit:
    """fit_t1 and check_t1: ok when the fit converged and the check passed (the trust rule of the T1 Experiments)."""
    r = fit_t1(t, y, model=model, fock=fock, drop_last=drop_last)
    if r["ok"]:
        judge(r, check_t1(r, min_snr=min_snr, span_frac=span_frac, max_rel_err=max_rel_err))
    return r
