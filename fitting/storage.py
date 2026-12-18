"""Storage swaps (M1-Sj) and their Floquet pulses: the error-amplification estimators and checks of the storage,
Floquet and phase-matrix calibration (autocal phases ``storage`` and ``floquet``; ``ErrorAmplificationExperiment``,
``SidebandStarkAmplificationExperiment``).

The chevron (``fitting.chevron``, ``STORAGE_FIT`` and ``AUTOCAL_STORAGE``) and the swap length Rabi
(``fitting.rabi``, ``SWAP_AUTOCAL``) find the swap resonance and the pi length; error amplification then refines the
frequency and the gain at that pi length.

``fit_swap_ea(x, prod, rows)``: the product peak of an error-amplification scan of the storage swap
(``fitting.error_amplification.fit_error_amplification`` with the first-point spike guard) and three model-free
numbers the step needs when the Gaussian does not describe the pattern:
- ``product_median``: a scan that holds the resonance has a narrow peak over a dark baseline; a median >= 0.5 means
  the swap does nothing in the window (12-13, 0.40 mA M1-S5 cf5hb, finding 1 of docs/status/autocal.md);
- the mirror centre of the raw rows (``mirror_center``: the chevron is symmetric about the resonance) and its
  quality ``mirror_corr`` (1 - half the mean squared difference of the standardised mirror sides: 1 for a perfectly
  symmetric pattern, about 0 for noise, at least 0.25 of the span on each side);
- the sharpest product peak (``sharp_contrast``, ``sharp_x``: its value minus the mean of the points 3-9 steps away on
  both sides; 10-19 M1-S4: the resonance had 0.85, spikes on the off-resonant plateau about 0.3; both sides must have
  their full neighbours, 12-10 M1-S6).

``check_swap_ea(fit, param=..., fine=..., step=...)``: autocal's storage rule (``SWAP_EA_AUTOCAL``). It returns the
verdict and the value to write, since the frequency step can fall back to another centre:
- the Gaussian check (``check_error_amplification`` with R^2 >= 0.6: the product of 7 rows at 50 reps has a noisy
  baseline; 10-19 a clean fine peak had 0.81);
- frequency, coarse: no swap pattern when the product median >= 0.5; when the product fit fails or is more than 3
  steps from the mirror centre, the mirror centre is used if it lies in the middle 44 % of the window and the pattern
  is symmetric (``min_mirror_corr`` 0.75; finding 17: the fallback passed a fit of R^2 0.16, S6 cgb5v, and passed
  rows of pure noise, whose mirror centre also lies somewhere in the middle; the mirror quality of the stored scans
  that passed by the fallback with a dark baseline is 0.79-0.98, of the stored noise scans 0.40-0.50 and of synthetic
  noise rows 0.1-0.4); else a sharp product peak (contrast > 0.5) moves the window,
  else the resonance is not in the window;
- frequency, fine: the product fit and the mirror centre agree within 3 steps;
- gain: with ``baseline`` (the coarse gain scan, 12-14 M1-S7 c7e3c: a plateau over half the window passed with
  R^2 0.87) the product median < 0.5; a failed gain scan whose maximum sits at a window end (inside max < 0.7)
  moves the window to that end (10-19: +15 % was not enough after the cooldown).

``check_floquet_ea(fit, x, prod)`` (the 11-07 rule of the Floquet pi/N pulse, ``FLOQUET_EA_AUTOCAL``): the centre
inside the scan, its error below a quarter of the span, and a product peak (height >= 0.3, snr >= 3); a clean peak at
or just past the edge, or a maximum at a window end, moves the window. ``check_stark_phase(fit)`` (the pairwise phase
matrix, ``STARK_AUTOCAL``): the same with an absolute phase error limit (coarse 1.5 deg, fine 0.5 deg) and no
window-end rule. ``check_swap_converged(gains, freqs)``: the last accepted gain and frequency steps hardly move the
value (1 %, 1.5 kHz; finding 11).

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import quality as Q
from fitting.contract import failed
from fitting.error_amplification import (
    EAFit,
    check_error_amplification,
    fit_error_amplification,
)

SWAP_EA_AUTOCAL = dict(min_r2=0.6, max_median=0.5, agree_steps=3.0, mirror_window=0.22, min_mirror_corr=0.75,
                       min_sharp=0.5, max_inside=0.7)
FLOQUET_EA_AUTOCAL = dict(max_err_frac=0.25, min_amp=0.3, min_snr=3.0, min_r2=0.6, max_inside=0.7)
STARK_AUTOCAL = dict(coarse=dict(max_err=1.5, min_amp=0.3, min_snr=3.0, min_r2=0.6),
                     fine=dict(max_err=0.5, min_amp=0.3, min_snr=3.0, min_r2=0.6))
STARK_TRUST = STARK_AUTOCAL["fine"]
CONVERGED_AUTOCAL = dict(tol_gain=0.01, tol_freq=0.0015)


class SwapEAFit(EAFit, total=False):
    product_median: float
    mirror_center: float
    mirror_corr: float
    sharp_contrast: float
    sharp_x: float


def mirror_center(x, rows, min_half=0.25) -> tuple[float, float]:
    """(centre, quality) of the mirror symmetry of the rows (module doc). NaN, NaN when it cannot be computed."""
    try:
        x = np.asarray(x, float).ravel()
        y = np.atleast_2d(np.asarray(rows, float))
    except (TypeError, ValueError):
        return np.nan, np.nan
    n = x.size
    if y.shape[-1] != n or n < 8 or not np.all(np.isfinite(y)) or np.std(y) == 0:
        return np.nan, np.nan
    y = (y - y.mean()) / y.std()
    best = (np.inf, 0)
    for i in range(int(min_half * n), int((1 - min_half) * n)):
        m = min(i, n - 1 - i)
        r = float(np.mean((y[:, i - m:i][:, ::-1] - y[:, i + 1:i + 1 + m]) ** 2))
        if r < best[0]:
            best = (r, i)
    return float(x[best[1]]), float(1.0 - best[0] / 2.0)


def sharp_peak(y, lo=3, hi=9) -> tuple[float, int | None]:
    """(local contrast, index) of the sharpest product peak (module doc); (-inf, None) when the trace is too short."""
    y = np.asarray(y, float)
    best = (-np.inf, None)
    for i in range(hi, len(y) - hi):
        nb = np.r_[y[i - hi:i - lo + 1], y[i + lo:i + hi + 1]]
        if len(nb) == 2 * (hi - lo + 1):
            c = float(y[i] - nb.mean())
            if c > best[0]:
                best = (c, i)
    return best


def fit_swap_ea(x, prod, rows=None, *, drop_spike=True) -> SwapEAFit:
    """The product-peak fit of a storage-swap error amplification and the model-free numbers of the module doc.
    x: the scanned values; prod: the normalised product (``ea_product``); rows: the raw rows [N, x] for the mirror
    centre (the first point is left out with it when the spike guard drops it). ``_x``, ``_y``: the fitted points."""
    r = fit_error_amplification(x, prod, drop_spike=drop_spike)
    out: dict = dict(r)
    if "_x" not in out or np.size(out["_x"]) == 0:
        return failed(SwapEAFit, r.get("rule", "error amplification peak"), r.get("reason") or "no data",
                      first_point_dropped=False, _x=np.empty(0), _y=np.empty(0))
    xx, yy = np.asarray(out["_x"], float), np.asarray(out["_y"], float)
    out["product_median"] = float(np.median(yy))
    xc, q = np.nan, np.nan
    if rows is not None:
        rr = np.atleast_2d(np.asarray(rows, float))
        if rr.shape[-1] == np.size(x):
            rr = rr[:, 1:] if out.get("first_point_dropped") else rr
            xc, q = mirror_center(xx, rr)
    out["mirror_center"], out["mirror_corr"] = xc, q
    c, i = sharp_peak(yy)
    out["sharp_contrast"] = float(c) if np.isfinite(c) else np.nan
    out["sharp_x"] = float(xx[i]) if i is not None else np.nan
    return out


def _peak_check(fit, min_r2):
    """(ok, reason, edge_only) of the Gaussian check; a failed fit gives its own reason."""
    if not fit.get("ok"):
        return False, fit.get("reason") or "no fit", False
    reason, edge_only = check_error_amplification(fit, min_r2=min_r2)
    return not reason, reason, edge_only if reason else False


def _window_end(x, prod, max_inside):
    """The end value when the maximum of the product sits at a window end and the inside has nothing near 1."""
    prod = np.asarray(prod, float)
    if prod.size < 5 or not np.all(np.isfinite(prod)):
        return None, np.nan
    i = int(np.argmax(prod))
    inside = float(np.max(prod[2:-2]))
    if (i <= 1 or i >= len(prod) - 2) and inside < max_inside:
        return float(np.asarray(x, float)[i]), inside
    return None, inside


def check_swap_ea(fit: dict, *, param: str, fine: bool = False, baseline: bool = False, step: float = np.nan,
                  min_r2=0.6, max_median=0.5, agree_steps=3.0, mirror_window=0.22, min_mirror_corr=0.75,
                  min_sharp=0.5, max_inside=0.7) -> dict:
    """The verdict of a storage-swap error amplification (module doc): dict(reason ('' = pass), value (to write; on a
    window move the new centre), how ('product', 'symmetry', 'sharp product peak', 'window end (optimum
    outside)'), recentre (move the window and repeat), edge_only)."""
    x, prod = np.asarray(fit.get("_x", []), float), np.asarray(fit.get("_y", []), float)
    ok, reason, edge_only = _peak_check(fit, min_r2)
    val, how, recentre = float(fit.get("center", np.nan)), "product", bool(edge_only)
    if param == "frequency":
        xs, med = fit.get("mirror_center", np.nan), fit.get("product_median", np.nan)
        base_ok = med < max_median
        agree = ok and abs(val - xs) <= agree_steps * step
        if not fine and not base_ok:                      # no swap in the window: nothing to centre on (12-13 S5)
            ok, agree, recentre = False, True, False
            reason = Q.Why(f"no swap pattern: rows bright across the window (product median {med:.2f})", Q.NOISE)
        if not agree:
            span = (x[-1] - x[0]) if x.size else np.nan
            central = x.size and abs(xs - (x[0] + x[-1]) / 2) <= mirror_window * span
            if fine:
                ok = False
                reason = reason or Q.Why(f"product fit {val:.5f} and symmetry centre {xs:.5f} disagree", Q.SHAPE)
            elif central and fit.get("mirror_corr", np.nan) >= min_mirror_corr:
                ok, val, how, reason = True, float(xs), "symmetry", ""
            elif central:
                ok = False
                reason = Q.Why(f"product fit failed and the rows are not mirror symmetric (quality "
                               f"{fit.get('mirror_corr', np.nan):.2f} < {min_mirror_corr}): no resonance pattern",
                               Q.NOISE)
            else:
                c, xp = fit.get("sharp_contrast", np.nan), fit.get("sharp_x", np.nan)
                if np.isfinite(xp) and c > min_sharp:     # the plateau is off resonance: centre on the resonance, repeat
                    val, how, recentre = float(xp), "sharp product peak", True
                    reason = Q.Why(f"symmetry centre at the edge; sharp product peak at {val:.5f} (contrast {c:.2f})",
                                   Q.EDGE)
                else:
                    reason = Q.Why("symmetry centre at the edge: resonance not inside the scan", Q.EDGE)
                ok = False
    elif param == "gain":
        if baseline and ok:
            med = fit.get("product_median", np.nan)
            if not med < max_median:
                ok = False
                reason = Q.Why(f"no gain peak: product high over most of the window (median {med:.2f})", Q.SHAPE)
        if not ok:
            end, inside = _window_end(x, prod, max_inside)
            if end is not None:
                val, recentre, how = end, True, "window end (optimum outside)"
                reason = Q.Why(f"maximum at the window end ({val:.0f}), nothing inside above {inside:.2f}: window "
                               "moved", Q.EDGE)
    else:
        return dict(reason=f"unknown parameter {param!r}", value=np.nan, how="", recentre=False, edge_only=False)
    reason = "" if ok else (reason or "no fit")
    recentre = bool(recentre and not ok and how in ("product", "sharp product peak", "window end (optimum outside)"))
    return dict(reason=reason, value=float(val), how=how, recentre=recentre, edge_only=bool(edge_only))


def check_floquet_ea(fit: dict, x, prod, *, max_err_frac=0.25, min_amp=0.3, min_snr=3.0, min_r2=0.6,
                     max_inside=0.7) -> dict:
    """The 11-07 accept rule of a Floquet pi/N error amplification (module doc): dict(reason, value, recentre,
    peak). x, prod: the scan and its product as the Experiment stored them (no spike guard)."""
    x, prod = np.asarray(x, float), np.asarray(prod, float)
    _, _, edge_only = _peak_check(fit, min_r2)
    opt, err = float(fit.get("center", np.nan)), float(fit.get("center_err", np.nan))
    lo, hi = (float(x.min()), float(x.max())) if x.size else (np.nan, np.nan)
    amp, snr = fit.get("height", np.nan), fit.get("snr", np.nan)
    peak = bool(amp >= min_amp and snr >= min_snr)
    ok = bool(np.isfinite(opt) and lo < opt < hi and np.isfinite(err) and err < max_err_frac * (hi - lo) and peak)
    val, recentre, reason = opt, False, ""
    if not ok:
        end, _ = _window_end(x, prod, max_inside)
        if edge_only and np.isfinite(opt) and lo - (hi - lo) < opt < hi + (hi - lo):
            recentre = True
            reason = Q.Why(f"fit {opt:.6g} at or past the scan edge: centre moved", Q.EDGE)
        elif end is not None:
            val, recentre = end, True                     # optimum outside the window: centre on that end, repeat
            reason = Q.Why(f"maximum at the window end ({val:.6g}), nothing inside above {max_inside}: window moved",
                           Q.EDGE)
        else:
            reason = (Q.Why(f"fit {opt:.6g} outside the scan [{lo:.6g}, {hi:.6g}]", Q.EDGE) if not (lo < opt < hi)
                      else Q.Why(f"no product peak (contrast {_f(amp):.2f}, SNR {_f(snr):.1f})", Q.NOISE) if not peak
                      else Q.Why(f"fit error {err:.3g} not below a quarter of the span", Q.NOISE))
    return dict(reason=reason, value=float(val), recentre=recentre, peak=peak)


def check_stark_phase(fit: dict, x, *, max_err=0.5, min_amp=0.3, min_snr=3.0, min_r2=0.6) -> str:
    """The check of a phase-matrix peak (``SidebandStarkAmplificationExperiment``, a periodic product fit): '' or the
    reason. A clean peak at or just past the scan edge gives a reason with code EDGE (``stark_recentre``)."""
    return _stark(fit, x, max_err, min_amp, min_snr, min_r2)[0]


def stark_recentre(fit: dict, x, *, max_err=0.5, min_amp=0.3, min_snr=3.0, min_r2=0.6) -> bool:
    """True when the phase check failed only because the clean peak sits at or just past the scan edge."""
    return _stark(fit, x, max_err, min_amp, min_snr, min_r2)[1]


def _stark(fit, x, max_err, min_amp, min_snr, min_r2):
    x = np.asarray(x, float)
    _, _, edge_only = _peak_check(fit, min_r2)
    opt, err = float(fit.get("center", np.nan)), float(fit.get("center_err", np.nan))
    lo, hi = (float(x.min()), float(x.max())) if x.size else (np.nan, np.nan)
    amp, snr = fit.get("height", np.nan), fit.get("snr", np.nan)
    peak = bool(amp >= min_amp and snr >= min_snr)
    if np.isfinite(opt) and lo < opt < hi and np.isfinite(err) and err < max_err and peak:
        return "", False
    if edge_only and np.isfinite(opt) and lo - (hi - lo) < opt < hi + (hi - lo):
        return Q.Why(f"phase {opt:.3f} at or past the scan edge: centre moved", Q.EDGE), True
    return ((Q.Why(f"phase {opt:.3f} outside the scan [{lo:.3f}, {hi:.3f}]", Q.EDGE) if not (lo < opt < hi)
             else Q.Why(f"no product peak (contrast {_f(amp):.2f}, SNR {_f(snr):.1f})", Q.NOISE) if not peak
             else Q.Why(f"phase fit error {err:.3g} deg not below {max_err}", Q.NOISE)), False)


def check_swap_converged(gains, freqs, *, tol_gain=0.01, tol_freq=0.0015) -> str:
    """Convergence of the storage swap calibration: gains, freqs = [(old, new), ...] of the accepted steps; the last
    step of each kind moves the gain by < tol_gain (relative) and the frequency by < tol_freq (MHz). '' or the reason.
    (1 %: a population error of sin^2(0.005 pi) = 2.5e-4, model number; the 24-pulse gain scan resolves about 1 %.)"""
    if not gains or not freqs:
        return Q.Why("no accepted gain or frequency step in this run", Q.NOISE)
    dg = abs(gains[-1][1] - gains[-1][0]) / abs(gains[-1][0]) if gains[-1][0] else np.inf
    df = abs(freqs[-1][1] - freqs[-1][0])
    if dg < tol_gain and df < tol_freq:
        return ""
    return Q.Why(f"not converged: gain {100 * dg:.2f} % (tol {100 * tol_gain} %), freq {1e3 * df:.2f} kHz "
                 f"(tol {1e3 * tol_freq} kHz)", Q.SHAPE)


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return v if np.isfinite(v) else 0.0
