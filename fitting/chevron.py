"""Chevron of a swap (sideband f_n-g_n+1, storage M1-Sj): the resonance frequency and the on-resonance swap rate
from a map of swap length x drive frequency, and the check of the fit.

``fit_chevron(freqs, t, z)``: z[i, k] is the readout at drive frequency freqs[i] after a swap of length t[k] (us).
1. Each row is fitted with a decaying sine (``fitting.oscillation.fit_decaysin``, decay origin at the first length):
   its rate (cyclic, MHz), its contrast 2|amp| at the first length, its R^2.
2. The rows that oscillate (R^2 >= ``min_r2``, 0.5, and at least ``min_periods``, 1, periods in the length scan: a
   row of noise with a slow drift fits as a slow sine with a large "contrast"; 12-13, 0.40 mA f2-g3 c2e3v.12) and have at least ``min_contrast_frac`` (1/4) of the largest
   contrast (far rows oscillate fast and shallow: contrast Omega^2 / (Omega^2 + Delta^2)) are fitted with the
   generalised Rabi rate rate(f) = sqrt(rabi^2 + (f - f0)^2) (``fitting.models.rabi_rate``).
   -> f0, rabi, pi_length = 1 / (2 rabi), each with its error (covariance scaled by the reduced chi-square, as
   curve_fit). This is the method of autocal's storage chevron (``experiments/autocal/_storage.chevron_fit``, 12-13):
   the rate is a property of the whole row, so it does not depend on which row happens to have the largest contrast.
The result also gives best_contrast_freq, the row with the largest fitted contrast: the old rule of
``ChevronFitting`` (``best_frequency_contrast``), quantised to the frequency grid, kept to compare.

``fit_chevron(..., **STORAGE_FIT)`` (the storage swap): a row counts from half a period (``min_periods`` 0.5) and
with 0.15 of the largest contrast. A slow storage swap (0.40 mA M1-S6, pi 7-15 us) has only 0.5-0.75 periods in its
resonant rows, which are the cleanest rows of the map (R^2 0.98-0.99: cc4hh at gain 1500, c7mqr.2 at 3000); with one
period they drop out and the map is refused. A half period is a full swap: a monotonic drift of noise (the ladder case
above) does not start at the photon-in-M1 level and does not follow the rate form, which the storage check tests.

``check_chevron(fit)`` (autocal's storage rule):
  at least ``min_rows`` rows oscillate (storage 5; ladder 3);
  f0 inside the scan with ``edge_steps`` frequency steps free at both ends (storage 0.5; ladder 0). The ladder
  window is the 5 MHz below the stored value on a 0.5 MHz grid, so a resonance near the window edge has rows on one
  side only, and the rate fit still places it (12-13, 0.40 mA f2-g3 c2e3v.11 and its retry .12, the same window: 4
  and 3 rows, f0 1996.18 and 1996.03 MHz, 0.37 and 0.21 MHz above the lowest row; the N = 1 map of that run 1996.26);
  the rates follow the generalised Rabi form: rms of the rate residuals < ``max_rate_rms_rel`` (0.4) x rabi;
  with ``start_high`` the row nearest f0 starts above its mean (a storage swap starts with the photon in M1; the
  ladder chevron starts its lengths at 2 us, so the start level says nothing there);
  ``min_rows_each_side`` used rows below and above f0 (storage 1): the minimum of the rates is bracketed, so f0 is
  not an extrapolation from one side (the rate-fit form of finding 4 of docs/status/autocal.md: a best row at an end
  of the window means the window must move);
  ``max_step_rabi``: the frequency step at most this many on-resonance rates (storage 1.5; finding 16: a window of
  1.2 MHz in 11 rows is too coarse for a 33-70 kHz swap, only 2 rows oscillate). The stored accepted storage chevrons
  have 0.27-1.05; ``theory.storage_seeds.chevron_window`` places a window of about 6 rates in 11 rows (0.6).
When the window is the problem (f0 near or past an edge, or the minimum not bracketed) and the rate fit itself is
good, ``next_window_center(fit)`` gives the centre to move to (f0, at most one span away), for a repeat.
``AUTOCAL_STORAGE`` / ``AUTOCAL_LADDER`` are autocal's limits, ``TRUST`` the trust rule of the 2D
``LengthRabiGeneralF0g1Experiment`` (a sideband chevron, as the ladder).

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import quality as Q
from fitting.contract import Estimate, checks, failed, fit_model, from_fit, judge
from fitting.oscillation import fit_decaysin

AUTOCAL_STORAGE = dict(min_rows=5, edge_steps=0.5, max_rate_rms_rel=0.4, start_high=True, min_rows_each_side=1,
                       max_step_rabi=1.5)
AUTOCAL_LADDER = dict(AUTOCAL_STORAGE, min_rows=3, edge_steps=0.0, start_high=False, min_rows_each_side=0,
                      max_step_rabi=None)
TRUST = AUTOCAL_LADDER
TRUST_STORAGE = AUTOCAL_STORAGE
STORAGE_FIT = dict(min_periods=0.5, min_contrast_frac=0.15)


class ChevronFit(Estimate, total=False):
    f0: float
    f0_err: float
    rabi: float
    rabi_err: float
    pi_length: float
    pi_length_err: float
    rate_rms_rel: float
    rows_fitted: int
    rows_used: int
    contrast_at_f0: float
    contrast_max: float
    start_high_at_f0: bool
    best_contrast_freq: float
    lo: float
    hi: float
    step: float
    rows_below: int
    rows_above: int
    step_rabi: float


def _r2(y, yfit):
    tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - yfit) ** 2)) / tot if tot > 0 else 0.0


def fit_row(t, y):
    """One chevron row: rate (cyclic MHz), its error, contrast 2|amp| at the first length, R^2, rms of the residuals,
    start_high (the first three points above the mean). None when the row cannot be fitted."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if t.size < 6 or not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))) or np.ptp(y) <= 0:
        return None
    fit, _ = fit_decaysin(t, y, x0=float(t[0]))
    if fit is None:
        return None
    return dict(rate=float(fit.values["freq"]), rate_err=float(fit.errors["freq"]), contrast=2 * abs(fit.values["amp"]),
                r2=_r2(y, fit.yfit), rms=float(np.std(y - fit.yfit)), start_high=bool(np.mean(y[:3]) > np.mean(y)))


def fit_chevron(freqs, t, z, *, min_r2=0.5, min_periods=1.0, min_contrast_frac=0.25) -> ChevronFit:
    """Resonance and swap rate of a chevron (module doc). freqs (MHz), t (us; 1D, or 2D with one equal row per
    frequency), z [len(freqs), len(t)]. The rows are in ``_rows`` (freq, rate, rate_err, contrast, r2, used)."""
    rule = "chevron"
    try:
        f = np.asarray(freqs, float).ravel()
        t = np.asarray(t, float)
        t = t[0] if t.ndim > 1 else t.ravel()
        z = np.atleast_2d(np.asarray(z, float))
    except (TypeError, ValueError):
        return failed(ChevronFit, rule, "freqs, t or z is not numeric")
    if z.shape != (f.size, t.size):
        return failed(ChevronFit, rule, f"z has shape {z.shape}, need ({f.size}, {t.size}) (frequencies x lengths)")
    if f.size < 3:
        return failed(ChevronFit, rule, f"{f.size} frequencies, need at least 3")
    lo, hi = float(f.min()), float(f.max())
    step = float(np.median(np.abs(np.diff(f))))
    rows = [fit_row(t, zi) for zi in z]
    span = float(np.ptp(t))
    good = [i for i, r in enumerate(rows) if r and r["r2"] >= min_r2 and r["rate"] * span >= min_periods]
    base = dict(lo=lo, hi=hi, step=step, rows_fitted=len(good))
    table = dict(freq=f, rate=np.array([r["rate"] if r else np.nan for r in rows]),
                 rate_err=np.array([r["rate_err"] if r else np.nan for r in rows]),
                 contrast=np.array([r["contrast"] if r else np.nan for r in rows]),
                 r2=np.array([r["r2"] if r else np.nan for r in rows]), used=np.zeros(f.size, bool))
    if not good:
        return failed(ChevronFit, rule, "no chevron row oscillates (R^2 below the limit in every row)", _rows=table,
                      **base)
    cmax = max(rows[i]["contrast"] for i in good)
    use = [i for i in good if rows[i]["contrast"] >= min_contrast_frac * cmax]
    table["used"][use] = True
    best_c = float(f[int(np.nanargmax(np.where(np.isfinite(table["contrast"]), table["contrast"], -np.inf)))])
    base.update(rows_used=len(use), contrast_max=float(cmax), best_contrast_freq=best_c)
    if len(use) < 3:
        return failed(ChevronFit, rule, f"{len(use)} rows with contrast, need at least 3 for the rate fit",
                      _rows=table, **base)
    fu, w = f[use], table["rate"][use]
    k = int(np.argmin(w))
    fit, why = fit_model("rabi_rate", fu, w, [dict(f0=float(fu[k]), rabi=float(w[k]))])
    if fit is None:
        return failed(ChevronFit, rule, f"no fit of the rates to the generalised Rabi form: {why}", _rows=table,
                      **base)
    fit.values["rabi"] = abs(fit.values["rabi"])
    f0, om = fit.values["f0"], fit.values["rabi"]
    resid = w - fit(fu)
    i0 = int(np.argmin(np.abs(f - f0)))
    r0 = rows[i0]
    # chi2_red against the rate errors of the row fits (the white-noise estimate of from_fit means nothing for a
    # handful of rates)
    werr = table["rate_err"][use]
    chi2 = (float(np.sum((resid / werr) ** 2) / fit.nfree) if fit.nfree > 0 and np.all(np.isfinite(werr) & (werr > 0))
            else np.nan)
    out = from_fit(ChevronFit, rule, fit, fu, w, amp=cmax, **base,
                   rows_below=int(np.sum(fu < f0)), rows_above=int(np.sum(fu > f0)),
                   step_rabi=step / om if om > 0 else np.nan,
                   rate_rms_rel=float(np.sqrt(np.mean(resid ** 2)) / om) if om > 0 else np.nan,
                   contrast_at_f0=float(r0["contrast"]) if r0 else np.nan,
                   start_high_at_f0=bool(r0["start_high"]) if r0 else False, _rows=table)
    out["model"] = ""            # the result's curve is the rate fit; the map itself has no model curve here
    out["chi2_red"] = chi2
    out["snr"] = float(np.median([rows[i]["contrast"] / max(rows[i]["rms"], 1e-12) for i in use]))
    out["pi_length"] = 1.0 / (2.0 * om) if om > 0 else np.nan
    out["pi_length_err"] = fit.propagate(lambda rabi, **_: 1.0 / (2.0 * abs(rabi)))
    if not (np.isfinite(out["f0_err"]) and np.isfinite(out["rabi_err"])):
        out.update(ok=False, reason="the rate fit has no finite errors (too few rows or degenerate)")
    return out


def check_chevron(fit: dict, *, min_rows=5, edge_steps=0.5, max_rate_rms_rel=0.4, start_high=False,
                  min_rows_each_side=0, max_step_rabi=None) -> str:
    """The check of a chevron fit (module doc): '' or the reason of the first failed test. A None limit is not
    tested."""
    f0, lo, hi, step = fit["f0"], fit["lo"], fit["hi"], fit["step"]
    m = edge_steps * step
    below, above = fit.get("rows_below", 0), fit.get("rows_above", 0)
    sr = fit.get("step_rabi", np.nan)
    return checks([
        (fit["rows_fitted"] >= min_rows,
         f"only {fit['rows_fitted']} chevron rows oscillate (need {min_rows}): low signal-to-noise", Q.NOISE),
        (np.isfinite(f0) and lo + m <= f0 <= hi - m,
         f"chevron centre {f0:.4f} MHz not inside the scan [{lo:.4f}, {hi:.4f}] (center at the edge)", Q.EDGE),
        (not start_high or fit["start_high_at_f0"],
         "the resonance row does not start at the photon-in-M1 level (not a swap from M1)", Q.SHAPE),
        (fit["rate_rms_rel"] < max_rate_rms_rel,
         f"rates do not follow the generalised Rabi form (rms {fit['rate_rms_rel']:.2f} of Omega)", Q.SHAPE),
        (min(below, above) >= min_rows_each_side,
         (f"the rate minimum is not bracketed: {below} used rows below f0, {above} above (need {min_rows_each_side} "
          "each side; center at the edge)"), Q.EDGE),
        (max_step_rabi is None or not sr > max_step_rabi,
         (f"frequency step {step:.3g} MHz is {sr:.2f} on-resonance rates (max {max_step_rabi}): rows too coarse for "
          "this swap rate"), Q.UNRESOLVED),
    ])


def next_window_center(fit: dict) -> float:
    """The window centre for a repeat when only the window is wrong: f0 of a fit whose rates follow the generalised
    Rabi form (rms < 0.4 rabi, at least 3 rows used), moved at most one span from the old centre. NaN when the fit
    cannot place the resonance."""
    f0, lo, hi = fit.get("f0", np.nan), fit.get("lo", np.nan), fit.get("hi", np.nan)
    if not (fit.get("ok") and np.isfinite(f0) and fit.get("rows_used", 0) >= 3
            and fit.get("rate_rms_rel", np.inf) < 0.4):
        return np.nan
    c, span = 0.5 * (lo + hi), hi - lo
    return float(np.clip(f0, c - span, c + span))


def assess_chevron(freqs, t, z, **limits) -> ChevronFit:
    """fit_chevron and check_chevron with ``TRUST`` (overridden by ``limits``)."""
    r = fit_chevron(freqs, t, z)
    return judge(r, check_chevron(r, **{**TRUST, **limits})) if r["ok"] else r
