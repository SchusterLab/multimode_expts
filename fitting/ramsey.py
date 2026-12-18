"""Ramsey fringe: frequency, decay and the check of the fit. One estimator for the qubit Ramsey (``RamseyExperiment``,
ge and ef; autocal's Ramsey steps), the cavity-mode Ramsey (``CavityModeRamseyExperiment``, wait sweep) and the
single-gain displacement cavity Ramsey (``CavityDisplacementRamseyExperiment``).

``fit_ramsey(t, y, ramsey_freq)`` fits y = amp sin(2 pi freq t + phase) env(t) + offset with an exponential and a
Gaussian envelope (``fitting.oscillation.fit_decaysin``, envelope pinned at t = 0), from guessed start values; the
Gaussian wins only when it lowers the residual sum by more than ``gauss_ssr_margin`` (0.05). The detuning candidates
are ramsey_freq -+ freq (``f_adjust``, the smaller |value| first; its error is freq_err). ``snr`` is |amp| / rms of
the fit residuals, ``snr_white`` |amp| / the model-free white noise of the trace (``noise_sigma``).

``check_ramsey(fit)`` (guan's autocal rule ``ramsey``, which passed the device's Ramsey calibrations, plus a period
count):
  freq within ``band`` x |ramsey_freq| (0.25 to 1.75): outside it the sign of the detuning is ambiguous or the fringe
  is not the one the virtual detuning makes;
  freq_err below ``max_freq_err`` x |ramsey_freq| (0.15): that error is the error of a frequency correction;
  snr >= ``min_snr`` (2.5; a clean fringe that decays within the scan has ~3);
  decay time > 2 steps of t, and at least ``min_periods`` (0.5) fringe periods inside the scan: the fringe must reach
  its first turning point, else frequency and amplitude trade off. (Round 1 asked for 1 period; the autocal
  cross-check of 2026-12-14 showed 14 ladder Ramsey runs with 0.66-0.78 periods, a clean turning point and a
  frequency that repeats from day to day within its fit error: 0.1945, 0.1952, 0.1934 MHz for g0-e0, error
  0.003 MHz. autocal itself had no period count: ``AUTOCAL`` passes min_periods=None.)

For a displacement cavity Ramsey with a large |alpha| the fringe is not a sine (several Fock components beat, the
fringe becomes a train of narrow peaks), so the residual of a sine fit is mostly the harmonics, not noise. That
Experiment checks with ``DISPLACEMENT_RAMSEY_TRUST``: snr_noise="white" (the check reads ``snr_white``) and a floor
of 3 (the M1 Kerr sets of 12-12/13: 3.9 to 13 at the highest gains; pure noise gives about 1). The rule then says the
fringe is there, periodic at the expected frequency, with a resolved frequency. Kerr and chi come from the gain sweep
(``fitting.cavity_kerr``), not from one trace.

``fit_phase_fringe(phase_deg, y)``: the phase sweep of the cavity-mode Ramsey (``sweep='phase'``: fixed wait, the
phase of the second half stepped). ``fit_fringe`` fits y = B + A cos(phase - phase0) by linear least squares
(errors from the residual variance); A is proportional to the coherence at that wait, phase0 is the phase the
sequence adds. ok needs: at least ``min_points`` (6) phases (3 parameters, 3 left for the residual), the phases cover
the circle with no gap above ``max_gap_deg`` (90: else C and S trade off), and A >= ``min_sig`` (5) x its error, so
phase0 is known to about 1 / 5 rad (11 deg). A fringe below that is a measured loss of coherence, but its phase0
is noise; the rule is about the fitted numbers, both of them.

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import quality as Q
from fitting.contract import Estimate, checks, failed, finite_xy, from_fit, judge
from fitting.oscillation import fit_decaysin
from fitting.quality import first_failure, noise_sigma

TRUST = dict(min_snr=2.5, band=(0.25, 1.75), max_freq_err=0.15, min_periods=0.5, snr_noise="residual")
# the single-gain displacement cavity Ramsey (module doc)
DISPLACEMENT_RAMSEY_TRUST = dict(TRUST, snr_noise="white", min_snr=3.0)
AUTOCAL = dict(TRUST, min_periods=None)


class RamseyFit(Estimate, total=False):
    freq: float
    freq_err: float
    decay: float
    decay_err: float
    amp: float
    amp_err: float
    phase_deg: float
    phase_deg_err: float
    offset: float
    offset_err: float
    x0: float
    envelope: str
    snr_white: float
    ramsey_freq: float
    periods: float
    f_adjust: float
    f_adjust_err: float
    f_adjust_other: float
    span: float
    step: float
    ssr_exp: float
    ssr_gauss: float


def fit_ramsey(t, y, ramsey_freq, *, start: dict | None = None, gauss_ssr_margin=0.05, envelopes=("exp", "gauss"),
               rule="Ramsey") -> RamseyFit:
    """Ramsey fit (module doc). t in us, ramsey_freq in MHz (the virtual detuning). start: start values {amp, freq,
    phase_deg, decay, offset} (missing ones guessed). envelopes: the envelopes to try. ok: a fit converged."""
    x, yy, why = finite_xy(t, y, min_points=8)
    if why:
        return failed(RamseyFit, rule, why)
    try:
        rf = float(ramsey_freq)
    except (TypeError, ValueError):
        return failed(RamseyFit, rule, f"ramsey_freq = {ramsey_freq!r} is not a number")
    span = float(x.max() - x.min())
    step = float(np.median(np.abs(np.diff(x))))
    fits = {env: fit_decaysin(x, yy, start=start, envelope=env, x0=0.0) if env in envelopes else (None, "not tried")
            for env in ("exp", "gauss")}
    ssr = {env: f.ssr if f is not None else np.inf for env, (f, _) in fits.items()}
    if not np.isfinite(ssr["exp"]) and not np.isfinite(ssr["gauss"]):
        return failed(RamseyFit, rule, fits[envelopes[0]][1], ramsey_freq=rf, span=span, step=step)
    gauss = np.isfinite(ssr["gauss"]) and (not np.isfinite(ssr["exp"])
                                            or ssr["gauss"] < (1.0 - gauss_ssr_margin) * ssr["exp"])
    env = "gauss" if gauss else "exp"
    fit = fits[env][0]
    f = fit.values["freq"]
    adj = sorted((rf - f, rf + f), key=abs)
    sig = noise_sigma(yy)
    amp = fit.values["amp"]
    out = from_fit(RamseyFit, rule, fit, x, yy, amp=amp, envelope=env, ramsey_freq=rf, periods=f * span,
                   f_adjust=float(adj[0]), f_adjust_other=float(adj[1]), span=span, step=step,
                   ssr_exp=float(ssr["exp"]), ssr_gauss=float(ssr["gauss"]),
                   snr_white=float(min(abs(amp), np.ptp(yy)) / sig) if sig > 0 else 0.0)
    out.pop("x0_err", None)
    out["f_adjust_err"] = out["freq_err"]
    return out


def fit_echo(t, y, ramsey_freq, *, start: dict | None = None, drop_last=True) -> RamseyFit:
    """Ramsey echo (``RamseyEchoExperiment``): the fringe of the echo sequence with its virtual detuning, fitted with
    an exponential envelope only (decay = T2E), the last point left out (as the Experiment always did)."""
    try:
        t, y = np.asarray(t, float).ravel(), np.asarray(y, float).ravel()
    except (TypeError, ValueError):
        return failed(RamseyFit, "echo", "x or y is not numeric")
    if drop_last:
        t, y = t[:-1], y[:-1]
    return fit_ramsey(t, y, ramsey_freq, start=start, envelopes=("exp",), rule="echo")


def check_ramsey(fit: dict, *, min_snr=2.5, band=(0.25, 1.75), max_freq_err=0.15, min_periods=0.5,
                 snr_noise="residual") -> str:
    """The check of a Ramsey fit (module doc): '' or the reason of the first failed test."""
    if snr_noise not in ("residual", "white"):
        return f"snr_noise = {snr_noise!r}: use 'residual' or 'white'"
    f, ferr, rf, decay, step = fit["freq"], fit["freq_err"], fit["ramsey_freq"], fit["decay"], fit["step"]
    s = fit["snr_white"] if snr_noise == "white" else fit["snr"]
    arf = abs(rf)
    return checks([
        (arf > 0, "ramsey_freq = 0: no virtual detuning, the fringe frequency is not defined", Q.SHAPE),
        (band[0] * arf <= f <= band[1] * arf,
         f"fringe frequency {f:.4g} MHz outside {band[0]}-{band[1]} x ramsey_freq {arf:.4g} MHz (out of band)", Q.OUT_OF_BAND),
        (np.isfinite(ferr) and ferr < max_freq_err * arf,
         f"frequency fit error {ferr:.3g} MHz >= {max_freq_err} x ramsey_freq", Q.NOISE),
        (s >= min_snr, f"low signal-to-noise: {s:.1f} < {min_snr}", Q.NOISE),
        (abs(decay) > 2 * step, f"decays within two points ({abs(decay):.3g} us, step {step:.3g} us)", Q.UNRESOLVED),
        (min_periods is None or fit["periods"] >= min_periods,
         f"{fit['periods']:.2f} fringe periods in the scan, need {min_periods}", Q.SCAN_TOO_SHORT),
    ])


def assess_ramsey(t, y, ramsey_freq, *, start: dict | None = None, gauss_ssr_margin=0.05, **limits) -> RamseyFit:
    """fit_ramsey and check_ramsey with ``TRUST`` (overridden by ``limits``): the trust rule of the Ramsey
    Experiments."""
    r = fit_ramsey(t, y, ramsey_freq, start=start, gauss_ssr_margin=gauss_ssr_margin)
    return judge(r, check_ramsey(r, **{**TRUST, **limits})) if r["ok"] else r


def fringe(phase_deg, offset, amp, phase0_deg):
    """offset + amp * cos(phase - phase0), phases in degrees."""
    return offset + amp * np.cos(np.radians(np.asarray(phase_deg, float) - phase0_deg))


def fit_fringe(phase_deg, y):
    """Linear least squares of y = B + C cos(phase) + S sin(phase): amplitude A = hypot(C, S) and phase0 =
    atan2(S, C), with errors from the residual variance. Returns the data keys of a sweep='phase' analysis."""
    ph, y = np.radians(np.asarray(phase_deg, float)), np.asarray(y, float)
    X = np.column_stack([np.ones_like(ph), np.cos(ph), np.sin(ph)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    b, c, s = beta
    resid = y - X @ beta
    cov = np.sum(resid ** 2) / max(len(y) - 3, 1) * np.linalg.inv(X.T @ X)
    amp = float(np.hypot(c, s))
    amp_err = float(np.sqrt(c ** 2 * cov[1, 1] + s ** 2 * cov[2, 2] + 2 * c * s * cov[1, 2]) / amp) if amp > 0 else np.nan
    phase_err = float(np.degrees(np.sqrt(s ** 2 * cov[1, 1] + c ** 2 * cov[2, 2] - 2 * c * s * cov[1, 2]) / amp ** 2)) if amp > 0 else np.nan
    phase0 = float(np.degrees(np.arctan2(s, c)))
    return dict(fit_avgi=np.array([b, amp, phase0]), fringe_amp=amp, fringe_amp_err=amp_err, fringe_phase_deg=phase0,
                fringe_phase_err_deg=phase_err, fringe_offset=float(b))


FRINGE_KEYS = ("fringe_amp", "fringe_amp_err", "fringe_phase_deg", "fringe_phase_err_deg", "fringe_offset", "significance",
               "max_gap_deg", "n_phases")


def fit_phase_fringe(phase_deg, y, *, min_points=6, max_gap_deg=90.0, min_sig=5.0):
    """fit_fringe plus the trust rule of a phase sweep (module doc). Returns a flat dict: ok, reason, rule, the
    fit_fringe values, significance (A / A error), max_gap_deg (largest gap between the phases on the circle),
    n_phases."""
    rule = "Ramsey phase fringe"
    x, yy, why = finite_xy(phase_deg, y, min_points=3)
    out = dict(ok=False, reason="", rule=rule, **{k: np.nan for k in FRINGE_KEYS})
    if why:
        out["reason"] = why
        return out
    try:
        d = fit_fringe(x, yy)
    except Exception as e:     # noqa: BLE001
        out["reason"] = f"fit failed: {type(e).__name__}: {e}"
        return out
    ph = np.sort(np.mod(x, 360.0))
    gap = float(np.max(np.diff(np.append(ph, ph[0] + 360.0)))) if ph.size > 1 else 360.0
    sig = d["fringe_amp"] / d["fringe_amp_err"] if d["fringe_amp_err"] > 0 else np.nan
    out.update({k: float(d[k]) for k in FRINGE_KEYS[:5]}, significance=float(sig), max_gap_deg=gap,
               n_phases=float(x.size))
    out["reason"] = first_failure([
        (x.size >= min_points, f"{x.size} phases, need {min_points}"),
        (gap <= max_gap_deg, f"the phases leave a gap of {gap:.0f} deg on the circle (> {max_gap_deg:.0f})"),
        (np.isfinite(sig) and sig >= min_sig, f"no resolved fringe: amplitude / error = {sig:.1f} < {min_sig:g}"),
    ])
    out["ok"] = not out["reason"]
    return out
