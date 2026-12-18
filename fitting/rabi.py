"""Amplitude and length Rabi: the pi and pi/2 gains (lengths) from a decaying-sine fit, and the check of the fit.

``fit_amplitude_rabi(gain, y)`` fits y = amp sin(2 pi freq g + phase) exp(-(g - g0) / decay) + offset
(``fitting.oscillation.fit_decaysin``, g0 = the first gain, fixed) from the start values of the old
``AmplitudeRabiFitting`` (freq, amp and offset from ``guess_sinusoidal_params`` of all points, phase 3.14 deg (the
old code put pi radians in the degree field; kept, the four phase starts cover the circle anyway), decay 1e5). The
last point is left out, as before. The pi gain is the first extremum after the start that is the opposite of the
start value: from the fitted phase, pi = (3/4 - phase/360) / f when the signal starts at a maximum, (1/4 -
phase/360) / f when it starts at a minimum; pi/2 a quarter period earlier. Their errors come from the covariance of
freq and phase.

``fit_length_rabi(t, y)``: the same fit on a pulse-length sweep (t in us; ``LengthRabiGeneralF0g1Experiment``, the
f0-g1 sideband swap; start values all guessed, last point left out), pi and pi/2 lengths, the points per period, and
with ``levels`` = (Ig, Ie) (the single-shot g and e readout levels of the run, ``cfg.device.readout.Ig/Ie``) the
swap depth 2|amp| / |Ie - Ig|.

``check_rabi(fit)`` (guan's autocal rule ``rabi`` + ``_amprabi_eval``, which passed the device's calibrations):
  the pi value inside the scan with ``margin`` (3 %) free at both ends;
  snr = |amp| / rms of the fit residuals >= ``min_snr`` (4);
  for a length Rabi (autocal ``swap_rabi``) at least ``min_pts_per_period`` (6) scan points per Rabi period: a
  coarser scan aliases the oscillation (12-13, 0.40 mA M1-S6 cc75h: a full-contrast swap undersampled by the step
  was fitted at the wrong period and written);
  the oscillation starts within ``max_start_dev_deg`` (30) of an extremum, as a Rabi does: |90 - |phase||. (autocal
  checked pi/2 / pi in (0.3, 0.7) instead, ``hpi_ratio``; that accepts a start mid-swing, phase 0 gives 0.67, and
  rejects only phases from -39 to 0 degrees; the bf5 runs of 12-11 start 2 to 5 degrees from the minimum);
  pi < ``max_pi`` (amplitude Rabi: 32000, the DAC range);
  with ``start_high`` the curve starts above its mean (the first three points; ``start_high`` in the length Rabi
  result): a storage swap from M1 starts with the photon in M1, which the post pulses map to the bright level (12-13,
  0.40 mA M1-S6 cc75h: a fast, undersampled oscillation that started low was fitted at pi 0.123 us and written);
  depth >= ``min_depth`` (0.6) when the fit has a depth. A full swap moves the qubit between g and e, so its depth
  is the readout contrast, about 0.7 to 1.0 of the g-e span; a detuned swap gives a clean oscillation of only part
  of that depth. On the bf5 runs of 12-11 to 12-13: the ladder swaps (f0-g1, f1-g2, f2-g3) and the storage swaps
  the eye accepted have 0.75 to 1.00; the half-depth swaps the eye rejected (0.40 mA M1-S1 cr9wd, M1-S4 c8bht) have
  0.48 and 0.45, and an earlier M1-S1 swap (cbj9d) 0.35. 0.6 sits in that gap. Without levels (a run with no
  readout calibration) this test is skipped.
``AMPLITUDE_TRUST`` / ``LENGTH_TRUST`` are the limits of the Experiments' trust rules, ``AUTOCAL`` the limits of
autocal's Rabi steps, ``SWAP_AUTOCAL`` the limits of autocal's storage swap length Rabi (autocal's ``swap_rabi``:
the pi length inside the scan, snr >= 4, the curve starts high, >= 6 points per period). ``assess_amplitude_rabi`` / ``assess_length_rabi`` = fit + check with the trust limits.

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import quality as Q
from fitting.contract import Estimate, checks, failed, finite_xy, from_fit, judge
from fitting.oscillation import fit_decaysin, guess_freq, wrap180
from fitting.quality import inside

AMPLITUDE_TRUST = dict(min_snr=4.0, margin=0.03, max_start_dev_deg=30.0, max_pi=32000.0)
LENGTH_TRUST = dict(min_snr=4.0, margin=0.03, max_start_dev_deg=30.0, min_pts_per_period=6.0, min_depth=0.6)
AUTOCAL = dict(min_snr=4.0, margin=0.03, max_start_dev_deg=None, hpi_ratio=(0.3, 0.7), max_pi=32000.0)
SWAP_AUTOCAL = dict(min_snr=4.0, margin=0.03, max_start_dev_deg=None, start_high=True, min_pts_per_period=6.0)


class _Oscillation(Estimate, total=False):
    freq: float
    freq_err: float
    amp: float
    amp_err: float
    phase_deg: float
    phase_deg_err: float
    decay: float
    decay_err: float
    offset: float
    offset_err: float
    x0: float
    lo: float
    hi: float
    step: float
    pts_per_period: float


class AmplitudeRabiFit(_Oscillation, total=False):
    pi_gain: float
    pi_gain_err: float
    hpi_gain: float
    hpi_gain_err: float


class LengthRabiFit(_Oscillation, total=False):
    pi_length: float
    pi_length_err: float
    hpi_length: float
    hpi_length_err: float
    depth: float
    start_high: bool


def pi_hpi_from_phase(freq, phase_deg):
    """(pi, pi/2) of y = A sin(2 pi f g + phase) + ...: the first extremum opposite to the start value, and a
    quarter period before it. A phase in [-360, 360] (the fit bounds) is wrapped to [-180, 180]."""
    ph = wrap180(phase_deg)
    if abs(ph - 90) > abs(ph + 90):         # closer to -90: the signal starts near a minimum
        return (0.25 - ph / 360) / freq, (0.0 - ph / 360) / freq
    return (0.75 - ph / 360) / freq, (0.5 - ph / 360) / freq


def _rabi(keys, rule, name, x, y, start, drop_last):
    """Fit, pi and pi/2 with errors -> the result dict (ok False with a reason when the fit failed)."""
    xf, yf = (x[:-1], y[:-1]) if drop_last else (x, y)
    lo, hi = float(x.min()), float(x.max())
    step = float(np.median(np.abs(np.diff(x))))
    fit, why = fit_decaysin(xf, yf, start=start, x0=float(xf[0]))
    if fit is None:
        return failed(keys, rule, why, lo=lo, hi=hi, step=step)
    fit.values["phase_deg"] = wrap180(fit.values["phase_deg"])
    f, ph = fit.values["freq"], fit.values["phase_deg"]
    pi, hpi = pi_hpi_from_phase(f, ph)
    # the branch (start at a minimum or a maximum) is fixed at the fitted phase; the errors are local
    branch = abs(ph - 90) > abs(ph + 90)

    def _pi(k):
        def fn(freq, phase_deg, **_):
            p = wrap180(phase_deg)
            return ((0.25, 0.0)[k] if branch else (0.75, 0.5)[k]) / freq - p / 360 / freq
        return fn

    out = from_fit(keys, rule, fit, xf, yf, amp=fit.values["amp"], lo=lo, hi=hi, step=step,
                   pts_per_period=1.0 / (f * step))
    out.pop("x0_err", None)
    out.update({name: float(pi), f"{name}_err": fit.propagate(_pi(0)), f"h{name}": float(hpi),
                f"h{name}_err": fit.propagate(_pi(1))})
    if not np.isfinite(out["freq_err"]):
        out.update(ok=False, reason="fit did not converge (no error on the Rabi frequency)")
    return out


def fit_amplitude_rabi(gain, y, *, start: dict | None = None, drop_last=True) -> AmplitudeRabiFit:
    """Decaying-sine fit of an amplitude Rabi, pi and pi/2 gains with errors (module doc). start: start values
    {amp, freq, phase_deg, decay, offset} (missing ones: the module doc's defaults)."""
    rule = "amplitude Rabi"
    x, yy, why = finite_xy(gain, y, min_points=6)
    if why:
        return failed(AmplitudeRabiFit, rule, why)
    if start is None:            # from all points, as AmplitudeRabiFitting always did
        start = dict(freq=guess_freq(x, yy)[0], amp=float(np.ptp(yy) / 2), offset=float(np.mean(yy)),
                     phase_deg=np.pi, decay=1e5)
    return _rabi(AmplitudeRabiFit, rule, "pi_gain", x, yy, start, drop_last)


def fit_length_rabi(t, y, *, start: dict | None = None, drop_last=True, levels=None) -> LengthRabiFit:
    """Decaying-sine fit of a length Rabi (t in us), pi and pi/2 lengths with errors, points per period and, with
    levels = (Ig, Ie), the swap depth 2|amp| / |Ie - Ig| (module doc; NaN without levels)."""
    rule = "length Rabi"
    x, yy, why = finite_xy(t, y, min_points=6)
    if why:
        return failed(LengthRabiFit, rule, why)
    out = _rabi(LengthRabiFit, rule, "pi_length", x, yy, start, drop_last)
    span = abs(float(levels[1]) - float(levels[0])) if levels is not None else np.nan
    out["depth"] = 2.0 * abs(out["amp"]) / span if span > 0 else np.nan
    out["start_high"] = bool(np.mean(yy[:3]) > np.mean(yy))
    return out


def check_rabi(fit: dict, *, min_snr=4.0, margin=0.03, max_start_dev_deg=30.0, hpi_ratio=None, max_pi=None,
               min_pts_per_period=None, min_depth=None, start_high=None) -> str:
    """The check of a Rabi fit (module doc): '' or the reason of the first failed test. A None limit is not
    tested."""
    gain = "pi_gain" in fit
    pi, hpi = (fit["pi_gain"], fit["hpi_gain"]) if gain else (fit["pi_length"], fit["hpi_length"])
    lo, hi, s, ppp, ph = fit["lo"], fit["hi"], fit["snr"], fit["pts_per_period"], fit["phase_deg"]
    where = (f"pi gain {pi:.0f} outside the scan [{lo:.0f}, {hi:.0f}]" if gain else
             f"pi length {pi:.4g} us outside the scan [{lo:.4g}, {hi:.4g}]")
    start_dev = abs(90.0 - abs(ph))
    depth = fit.get("depth", np.nan)
    return checks([
        (inside(pi, lo, hi, margin), f"{where} (margin {margin:.0%})", Q.EDGE),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}", Q.NOISE),
        (not start_high or fit.get("start_high", True),
         "curve does not start at the photon-in-M1 level (not a swap from M1)", Q.SHAPE),
        (min_pts_per_period is None or ppp >= min_pts_per_period,
         f"oscillation too fast for the scan step: {ppp:.1f} points per period < {min_pts_per_period}", Q.UNRESOLVED),
        (max_start_dev_deg is None or start_dev <= max_start_dev_deg,
         f"the oscillation does not start at an extremum: {start_dev:.0f} deg from it > {max_start_dev_deg}", Q.SHAPE),
        (hpi_ratio is None or hpi_ratio[0] < hpi / pi < hpi_ratio[1],
         f"hpi / pi = {hpi / pi:.2f} not plausible (outside {hpi_ratio})", Q.SHAPE),
        (max_pi is None or pi < max_pi, f"pi gain {pi:.0f} >= {max_pi}", Q.LIMIT),
        (min_depth is None or not depth < min_depth,
         f"swap too shallow (detuned?): depth {depth:.2f} of the readout g-e span < {min_depth}", Q.SHAPE),
    ])


def assess_amplitude_rabi(gain, y, *, start: dict | None = None, drop_last=True, **limits) -> AmplitudeRabiFit:
    """fit_amplitude_rabi and check_rabi with ``AMPLITUDE_TRUST`` (overridden by ``limits``): the trust rule of
    ``AmplitudeRabiExperiment``."""
    r = fit_amplitude_rabi(gain, y, start=start, drop_last=drop_last)
    return judge(r, check_rabi(r, **{**AMPLITUDE_TRUST, **limits})) if r["ok"] else r


def assess_length_rabi(t, y, *, start: dict | None = None, drop_last=True, levels=None, **limits) -> LengthRabiFit:
    """fit_length_rabi and check_rabi with ``LENGTH_TRUST``: the trust rule of ``LengthRabiGeneralF0g1Experiment``."""
    r = fit_length_rabi(t, y, start=start, drop_last=drop_last, levels=levels)
    return judge(r, check_rabi(r, **{**LENGTH_TRUST, **limits})) if r["ok"] else r
