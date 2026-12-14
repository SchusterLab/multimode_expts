"""Ramsey fringe: frequency, decay and the trust rule of the fit. One estimator for the qubit Ramsey
(``RamseyExperiment``), the cavity-mode Ramsey (``CavityModeRamseyExperiment``, wait sweep) and the single-gain
displacement cavity Ramsey (``CavityDisplacementRamseyExperiment``).

``fit_ramsey(t, y, ramsey_freq)`` fits y = A sin(2 pi f t + phase) env(t) + y0 with an exponential and a Gaussian
envelope (``fitting.decaysin_analysis.fit_decaysin_with_envelope_selection``, envelope pinned at t = 0; the Gaussian
wins only when it lowers the residual sum by more than ``gauss_ssr_margin``), from the start values of
``fitting.fit_utils.guess_decaysin_params``. This is the fit ``RamseyFitting`` always made; it now calls this
function. The detuning candidates are ramsey_freq -+ f (``f_adjust``, the smaller |value| first).

ok needs (guan's autocal rule ``_checks.ramsey``, which passed the device's Ramsey calibrations, plus a period
count):
  a converged fit (finite parameters);
  f within ``band`` x |ramsey_freq| (0.25 to 1.75): outside it the sign of the detuning is ambiguous or the fringe
  is not the one the virtual detuning makes;
  the fit error of f below ``max_freq_err`` x |ramsey_freq| (0.15): that error is the error of a frequency
  correction;
  snr = |A| / rms of the fit residuals >= ``min_snr`` (2.5; a clean fringe that decays within the scan has ~3);
  decay time > 2 steps of t, and at least ``min_periods`` (0.5) fringe periods inside the scan: the fringe must
  reach its first turning point, else frequency and amplitude trade off. (Round 1 asked for 1 period; the autocal
  cross-check of 2026-12-14 showed 14 ladder Ramsey runs with 0.66-0.78 periods, a clean turning point and a
  frequency that repeats from day to day within its fit error: 0.1945, 0.1952, 0.1934 MHz for g0-e0, error
  0.003 MHz. The frequency-error test above is the precision check.)

For a displacement cavity Ramsey with a large |alpha| the fringe is not a sine (several Fock components beat, the
fringe becomes a train of narrow peaks), so the residual of a sine fit is mostly the harmonics, not noise. That
Experiment uses ``snr_noise="white"``: the noise is the model-free white noise of the trace (``noise_sigma``, from
second differences) and the floor ``min_snr`` is 3 (the M1 Kerr sets of 12-12/13: 3.9 to 13 at the highest gains;
pure noise gives about 1). The rule then says the fringe is there, periodic at the expected frequency, with a
resolved frequency. Kerr and chi come from the gain sweep (``fitting.cavity_kerr``), not from one trace.

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import fitting as fitter
from fitting.decaysin_analysis import fit_decaysin_with_envelope_selection
from fitting.fit_utils import guess_decaysin_params
from fitting.quality import NAN, finite_xy, first_failure, noise_sigma, snr, std_err

# fit_ramsey options of the single-gain displacement cavity Ramsey (module doc)
DISPLACEMENT_RAMSEY_TRUST = dict(snr_noise="white", min_snr=3.0)

KEYS = ("freq", "freq_err", "decay", "decay_err", "amp", "phase_deg", "offset", "snr", "ramsey_freq", "periods",
        "f_adjust", "f_adjust_other")


def _fail(reason, **extra):
    out = dict(ok=False, reason=reason, rule="Ramsey", envelope="", **{k: NAN for k in KEYS}, _p=None, _cov=None,
               _fit=None)
    out.update(extra)
    return out


def ramsey_curve(t, p, envelope="exp"):
    """The fitted fringe at t: fitter.decaysin or fitter.gaussdecaysin with the 6 parameters p."""
    return (fitter.gaussdecaysin if envelope == "gauss" else fitter.decaysin)(np.asarray(t, float), *p)


def fit_ramsey(t, y, ramsey_freq, *, fitparams=None, use_x0=False, gauss_ssr_margin=0.05, min_snr=2.5,
               band=(0.25, 1.75), max_freq_err=0.15, min_periods=0.5, snr_noise="residual"):
    """Ramsey fit and trust rule (module doc). t in us, ramsey_freq in MHz. fitparams: start values
    [A, f, phase_deg, decay, y0(, x0)] (default: guessed). Returns a flat dict: ok, reason, rule, envelope
    ('exp' / 'gauss'), freq, freq_err, decay, decay_err (us), amp, phase_deg, offset, snr, ramsey_freq, periods
    (f x scan length), f_adjust (the detuning candidate of smaller |value|), f_adjust_other; _p, _cov (6 parameters
    for ``ramsey_curve``) and _fit (the full output of the envelope selection). snr_noise: "residual" (snr = |A| /
    rms of the fit residuals) or "white" (|A| / ``noise_sigma(y)``; module doc)."""
    if snr_noise not in ("residual", "white"):
        return _fail(f"snr_noise = {snr_noise!r}: use 'residual' or 'white'")
    x, yy, why = finite_xy(t, y, min_points=8)
    if why:
        return _fail(why)
    try:
        rf = float(ramsey_freq)
    except (TypeError, ValueError):
        return _fail(f"ramsey_freq = {ramsey_freq!r} is not a number")
    try:
        if fitparams is None:
            fitparams = list(guess_decaysin_params(x, yy))
            if use_x0:
                fitparams.append(None)
        r = fit_decaysin_with_envelope_selection(x, yy, fitparams=list(fitparams), use_x0=use_x0,
                                                 gauss_ssr_margin=gauss_ssr_margin)
    except Exception as e:     # noqa: BLE001 - an estimator reports, it does not raise
        return _fail(f"fit failed: {type(e).__name__}: {e}", ramsey_freq=rf)
    p, cov, env = np.asarray(r["p"], float), np.asarray(r["cov"], float), r["envelope"]
    if not np.all(np.isfinite(p)):
        return _fail("fit did not converge", ramsey_freq=rf, envelope=env, _p=p, _cov=cov, _fit=r)
    amp, f, ph, decay, y0 = (float(v) for v in p[:5])
    f = abs(f)
    adj = sorted((rf - f, rf + f), key=abs)
    span = float(x.max() - x.min())
    step = float(np.median(np.abs(np.diff(x))))
    if snr_noise == "white":
        sig = noise_sigma(yy)
        s = float(min(abs(amp), np.ptp(yy)) / sig) if sig > 0 else 0.0
    else:
        s = snr(yy, ramsey_curve(x, p, env), amp)
    ferr, derr = std_err(cov, 1), std_err(cov, 3)
    out = dict(ok=False, reason="", rule="Ramsey", envelope=env, freq=f, freq_err=ferr, decay=abs(decay),
               decay_err=derr, amp=amp, phase_deg=ph, offset=y0, snr=s, ramsey_freq=rf, periods=f * span,
               f_adjust=float(adj[0]), f_adjust_other=float(adj[1]), _p=p, _cov=cov, _fit=r)
    arf = abs(rf)
    out["reason"] = first_failure([
        (arf > 0, "ramsey_freq = 0: no virtual detuning, the fringe frequency is not defined"),
        (band[0] * arf <= f <= band[1] * arf,
         f"fringe frequency {f:.4g} MHz outside {band[0]}-{band[1]} x ramsey_freq {arf:.4g} MHz"),
        (np.isfinite(ferr) and ferr < max_freq_err * arf,
         f"frequency fit error {ferr:.3g} MHz >= {max_freq_err} x ramsey_freq"),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}"),
        (abs(decay) > 2 * step, f"decays within two points ({abs(decay):.3g} us, step {step:.3g} us)"),
        (f * span >= min_periods, f"{f * span:.2f} fringe periods in the scan, need {min_periods}"),
    ])
    out["ok"] = not out["reason"]
    return out
