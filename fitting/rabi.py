"""Amplitude and length Rabi: the pi and pi/2 gains (lengths) from a decaying-sine fit, and the trust rule of the fit.

``fit_amplitude_rabi(gain, y)`` fits y = A sin(2 pi f g + phase) exp(-(g - g0) / decay) + y0 with
``fitting.fitting.fitdecaysin`` and the start values of the old ``AmplitudeRabiFitting`` (so the fitted numbers are
the ones the Experiments always showed; the last point is left out, as before). The pi gain is the first extremum
after the start that is the opposite of the start value: from the fitted phase, pi = (3/4 - phase/360) / f when the
signal starts at a maximum, (1/4 - phase/360) / f when it starts at a minimum; pi/2 a quarter period earlier.

ok needs (guan's autocal rule ``_checks.rabi`` + ``_amprabi_eval``, which passed the device's calibrations):
  a converged fit (finite parameters and a finite error of f);
  the pi gain inside the scan with ``margin`` (3 %) free at both ends;
  snr = |A| / rms of the fit residuals >= ``min_snr`` (4);
  the oscillation starts within ``max_start_dev_deg`` (30) of an extremum at gain 0, as a Rabi does: |90 - |phase||.
  (autocal checked pi/2 / pi in (0.3, 0.7) instead; that accepts a start mid-swing, phase 0 gives 0.67, and rejects
  only phases from -39 to 0 degrees; the bf5 runs of 12-11 start 2 to 5 degrees from the minimum);
  pi gain < ``max_gain`` (32000, the DAC range).

``fit_length_rabi(t, y)``: the same fit and pi/pi2 rule on a pulse-length sweep (``LengthRabiGeneralF0g1Experiment``,
the f0-g1 sideband swap; fit and start values of ``LengthRabiFitting``: fitter.fitdecaysin's own guess, last point left
out). ok needs the amplitude-Rabi checks without the DAC limit, plus (autocal ``_checks.swap_rabi``) at least
``min_pts_per_period`` (6) scan points per Rabi period: a coarser scan aliases the oscillation (12-13, 0.40 mA M1-S6
cc75h: a full-contrast swap undersampled by the step was fitted at the wrong period and written).
With ``levels`` = (Ig, Ie), the single-shot g and e readout levels of the run (``cfg.device.readout.Ig/Ie``, the
same levels the repo uses for (y - Ig) / (Ie - Ig)), ok also needs the swap depth 2|A| / |Ie - Ig| >= ``min_depth``
(0.6). A full swap moves the qubit between g and e, so its depth is the readout contrast, about 0.7 to 1.0 of the
g-e span; a detuned swap gives a clean oscillation of only part of that depth. On the bf5 runs of 12-11 to 12-13:
the ladder swaps (f0-g1, f1-g2, f2-g3) and the storage swaps the eye accepted have 0.75 to 1.00; the half-depth
swaps the eye rejected (0.40 mA M1-S1 cr9wd, M1-S4 c8bht) have 0.48 and 0.45, and an earlier M1-S1 swap (cbj9d)
0.35. 0.6 sits in that gap. Without levels (a run with
no readout calibration) this check is skipped.

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import fitting as fitter
from fitting.fit_utils import guess_sinusoidal_params
from fitting.quality import NAN, finite_xy, first_failure, inside, snr, std_err

KEYS = ("pi_gain", "hpi_gain", "freq", "freq_err", "amp", "phase_deg", "decay", "offset", "snr", "lo", "hi")


def _fail(reason, **extra):
    out = dict(ok=False, reason=reason, rule="amplitude Rabi", **{k: NAN for k in KEYS}, _p=None, _cov=None)
    out.update(extra)
    return out


def _wrap(ph):
    ph = float(ph)
    return ph - 360 if ph > 180 else ph + 360 if ph < -180 else ph


def pi_hpi_from_phase(freq, phase_deg):
    """(pi, pi/2) gains of y = A sin(2 pi f g + phase) + ...: the first extremum opposite to the start value, and a
    quarter period before it. A phase in [-360, 360] (the fit bounds) is wrapped to [-180, 180]."""
    ph = _wrap(phase_deg)
    if abs(ph - 90) > abs(ph + 90):         # closer to -90: the signal starts near a minimum
        return (0.25 - ph / 360) / freq, (0.0 - ph / 360) / freq
    return (0.75 - ph / 360) / freq, (0.5 - ph / 360) / freq


def _fit_decaysin(x, yy, fitparams, drop_last):
    """-> (p (6, phase wrapped), cov, xf, yf, '') or (None, None, xf, yf, why)."""
    xf, yf = (x[:-1], yy[:-1]) if drop_last else (x, yy)
    try:
        p, cov = fitter.fitdecaysin(xf, yf, fitparams=None if fitparams is None else list(fitparams))
        p = np.asarray(p, float)
        cov = np.asarray(cov, float)
    except Exception as e:     # noqa: BLE001 - an estimator reports, it does not raise
        return None, None, xf, yf, f"fit failed: {type(e).__name__}: {e}"
    if p.size == 5:
        p = np.append(p, xf[0])
    if not np.all(np.isfinite(p)) or p[1] <= 0:
        return p, cov, xf, yf, "fit did not converge"
    p[2] = _wrap(p[2])
    return p, cov, xf, yf, ""


def fit_amplitude_rabi(gain, y, *, fitparams=None, drop_last=True, min_snr=4.0, margin=0.03, max_start_dev_deg=30.0,
                       max_gain=32000.0):
    """Decaying-sine fit of an amplitude Rabi, pi and pi/2 gains, and the trust rule (module doc). fitparams: start
    values [A, f, phase_deg, decay, y0, g0] (None entries are guessed). Returns a flat dict: ok, reason, rule,
    pi_gain, hpi_gain, freq (1 / gain unit), freq_err, amp, phase_deg, decay, offset, snr, lo, hi (the scan), and
    _p, _cov (the 6 fit parameters, phase wrapped to [-180, 180], and their covariance, for fitter.decaysin)."""
    x, yy, why = finite_xy(gain, y, min_points=6)
    if why:
        return _fail(why)
    if fitparams is None:       # from all points, as AmplitudeRabiFitting always did
        try:
            freq0, amp0, off0 = guess_sinusoidal_params(x, yy)
        except Exception as e:     # noqa: BLE001
            return _fail(f"fit failed: {type(e).__name__}: {e}")
        fitparams = [amp0, freq0, np.pi, 100000, off0, None]
    p, cov, xf, yf, why = _fit_decaysin(x, yy, fitparams, drop_last)
    if why:
        return _fail(why, _p=p, _cov=cov)
    amp, f, ph, decay, y0, _ = (float(v) for v in p)
    pi, hpi = pi_hpi_from_phase(f, ph)
    s = snr(yf, fitter.decaysin(xf, *p), amp)
    ferr = std_err(cov, 1)
    lo, hi = float(x.min()), float(x.max())
    out = dict(ok=False, reason="", rule="amplitude Rabi", pi_gain=float(pi), hpi_gain=float(hpi), freq=f,
               freq_err=ferr, amp=amp, phase_deg=ph, decay=decay, offset=y0, snr=s, lo=lo, hi=hi, _p=p, _cov=cov)
    start_dev = abs(90.0 - abs(ph))
    out["reason"] = first_failure([
        (np.isfinite(ferr), "fit did not converge (no error on the Rabi frequency)"),
        (inside(pi, lo, hi, margin), f"pi gain {pi:.0f} outside the scan [{lo:.0f}, {hi:.0f}] (margin {margin:.0%})"),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}"),
        (start_dev <= max_start_dev_deg,
         f"the oscillation does not start at an extremum: {start_dev:.0f} deg from it > {max_start_dev_deg:.0f}"),
        (pi < max_gain, f"pi gain {pi:.0f} >= {max_gain:.0f}"),
    ])
    out["ok"] = not out["reason"]
    return out


LENGTH_KEYS = ("pi_length", "hpi_length", "freq", "freq_err", "amp", "phase_deg", "decay", "offset", "snr", "lo", "hi",
               "pts_per_period", "depth")


def fit_length_rabi(t, y, *, fitparams=None, drop_last=True, min_snr=4.0, margin=0.03, max_start_dev_deg=30.0,
                    min_pts_per_period=6.0, levels=None, min_depth=0.6):
    """Decaying-sine fit of a length Rabi (t in us), pi and pi/2 lengths, and the trust rule (module doc). Returns a
    flat dict: ok, reason, rule, pi_length, hpi_length (us), freq (MHz), freq_err, amp, phase_deg, decay, offset,
    snr, lo, hi, pts_per_period, depth (2|A| / |Ie - Ig|, NaN without ``levels``), and _p, _cov (for
    fitter.decaysin)."""
    rule = "length Rabi"

    def fail(reason, **extra):
        out = dict(ok=False, reason=reason, rule=rule, **{k: NAN for k in LENGTH_KEYS}, _p=None, _cov=None)
        out.update(extra)
        return out

    x, yy, why = finite_xy(t, y, min_points=6)
    if why:
        return fail(why)
    p, cov, xf, yf, why = _fit_decaysin(x, yy, fitparams, drop_last)
    if why:
        return fail(why, _p=p, _cov=cov)
    amp, f, ph, decay, y0, _ = (float(v) for v in p)
    pi, hpi = pi_hpi_from_phase(f, ph)
    s = snr(yf, fitter.decaysin(xf, *p), amp)
    ferr = std_err(cov, 1)
    lo, hi = float(x.min()), float(x.max())
    step = float(np.median(np.abs(np.diff(x))))
    ppp = 1.0 / (f * step)
    span = abs(float(levels[1]) - float(levels[0])) if levels is not None else NAN
    depth = 2.0 * abs(amp) / span if span > 0 else NAN
    out = dict(ok=False, reason="", rule=rule, pi_length=float(pi), hpi_length=float(hpi), freq=f, freq_err=ferr,
               amp=amp, phase_deg=ph, decay=decay, offset=y0, snr=s, lo=lo, hi=hi, pts_per_period=ppp, depth=depth, _p=p,
               _cov=cov)
    start_dev = abs(90.0 - abs(ph))
    out["reason"] = first_failure([
        (np.isfinite(ferr), "fit did not converge (no error on the Rabi frequency)"),
        (inside(pi, lo, hi, margin), f"pi length {pi:.4g} us outside the scan [{lo:.4g}, {hi:.4g}] (margin {margin:.0%})"),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}"),
        (ppp >= min_pts_per_period, f"oscillation too fast for the scan step: {ppp:.1f} points per period "
                                    f"< {min_pts_per_period:g}"),
        (start_dev <= max_start_dev_deg,
         f"the oscillation does not start at an extremum: {start_dev:.0f} deg from it > {max_start_dev_deg:.0f}"),
        (not depth < min_depth, f"swap too shallow (detuned?): depth {depth:.2f} of the readout g-e span "
                                f"< {min_depth:g}"),
    ])
    out["ok"] = not out["reason"]
    return out
