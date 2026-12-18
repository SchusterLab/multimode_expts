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

``ramsey_shift(ref, other)``: the frequency shift between two cavity Ramseys at the same drive (qubit in e against g:
chi; Stark drive on against off: the Stark shift).

``fit_phase_fringe(phase_deg, y)``: the phase sweep of the cavity-mode Ramsey (``sweep='phase'``: fixed wait, the
phase of the second half stepped): y = offset + amp cos(phase - phase0) by linear least squares (errors from the
residual variance); amp is proportional to the coherence at that wait, phase0 is the phase the sequence adds.
``check_phase_fringe`` (the trust rule, ``PHASE_FRINGE_TRUST``): at least ``min_points`` (6) phases (3 parameters,
3 left for the residual), the phases cover the circle with no gap above ``max_gap_deg`` (90: else C and S trade off),
and amp >= ``min_sig`` (5) x its error, so phase0 is known to about 1 / 5 rad (11 deg). A fringe below that is a
measured loss of coherence, but its phase0 is noise; the rule is about the fitted numbers, both of them.

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import quality as Q
from fitting.contract import (
    Estimate,
    checks,
    chi2_red,
    failed,
    finite_xy,
    from_fit,
    judge,
)
from fitting.oscillation import fit_decaysin
from fitting.quality import noise_sigma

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


class ShiftFit(Estimate, total=False):
    shift: float
    shift_err: float


def ramsey_shift(ref: dict, other: dict) -> ShiftFit:
    """The shift of the transition frequency between two Ramsey fits made with the same drive frequency and the same
    ramsey_freq: the cavity Ramsey with the qubit in e against g (the dispersive shift chi), or with a Stark drive
    against without (the Stark shift). The fringe runs at ramsey_freq + f_drive - f_mode, so f_mode(other) -
    f_mode(ref) = freq(ref) - freq(other); the error is the two fit errors in quadrature. ok when both fits are ok and
    their ramsey_freq agree."""
    rule = "Ramsey shift"
    if not (ref.get("ok") and other.get("ok")):
        return failed(ShiftFit, rule, f"a fit failed: {ref.get('reason') or other.get('reason') or 'not ok'}")
    if not np.isclose(ref["ramsey_freq"], other["ramsey_freq"]):
        return failed(ShiftFit, rule, f"ramsey_freq differs: {ref['ramsey_freq']} vs {other['ramsey_freq']} MHz")
    out = failed(ShiftFit, rule, "")
    out.update(ok=True, shift=float(ref["freq"] - other["freq"]),
               shift_err=float(np.hypot(ref["freq_err"], other["freq_err"])))
    return out


class PhaseFringeFit(Estimate, total=False):
    amp: float
    amp_err: float
    phase0_deg: float
    phase0_deg_err: float
    offset: float
    offset_err: float
    significance: float
    max_gap_deg: float
    n_phases: int


PHASE_FRINGE_TRUST = dict(min_points=6, max_gap_deg=90.0, min_sig=5.0)


def fit_phase_fringe(phase_deg, y) -> PhaseFringeFit:
    """y = offset + amp cos(phase - phase0) (``fitting.models.cos_fringe``) by linear least squares in
    B + C cos(phase) + S sin(phase): amp = hypot(C, S), phase0 = atan2(S, C), errors from the residual variance
    (module doc). Also significance = amp / amp_err, max_gap_deg (the largest gap between the phases on the circle)
    and n_phases. ok: the fit has a finite amplitude error (at least 4 phases)."""
    rule = "Ramsey phase fringe"
    x, yy, why = finite_xy(phase_deg, y, min_points=4)
    if why:
        return failed(PhaseFringeFit, rule, why, model="cos_fringe")
    ph = np.radians(x)
    X = np.column_stack([np.ones_like(ph), np.cos(ph), np.sin(ph)])
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    b, c, s = (float(v) for v in beta)
    resid = yy - X @ beta
    nfree = x.size - 3
    try:
        cov = np.sum(resid ** 2) / nfree * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return failed(PhaseFringeFit, rule, "the phases do not determine the fringe (singular design matrix)",
                      model="cos_fringe")
    amp = float(np.hypot(c, s))
    amp_err = float(np.sqrt(c ** 2 * cov[1, 1] + s ** 2 * cov[2, 2] + 2 * c * s * cov[1, 2]) / amp) if amp > 0 else np.nan
    phase_err = (float(np.degrees(np.sqrt(s ** 2 * cov[1, 1] + c ** 2 * cov[2, 2] - 2 * c * s * cov[1, 2]) / amp ** 2))
                 if amp > 0 else np.nan)
    phs = np.sort(np.mod(x, 360.0))
    gap = float(np.max(np.diff(np.append(phs, phs[0] + 360.0))))
    out = failed(PhaseFringeFit, rule, "")
    out.update(ok=bool(np.isfinite(amp_err)), reason="" if np.isfinite(amp_err) else "no error on the amplitude",
               model="cos_fringe", amp=amp, amp_err=amp_err, phase0_deg=float(np.degrees(np.arctan2(s, c))),
               phase0_deg_err=phase_err, offset=b, offset_err=float(np.sqrt(cov[0, 0])),
               significance=amp / amp_err if amp_err > 0 else np.nan, max_gap_deg=gap, n_phases=int(x.size),
               n_points=int(x.size), snr=Q.snr(yy, X @ beta, amp),
               chi2_red=chi2_red(yy, X @ beta, nfree))
    return out


def check_phase_fringe(fit: dict, *, min_points=6, max_gap_deg=90.0, min_sig=5.0) -> str:
    """The trust check of a phase fringe (module doc): '' or the reason of the first failed test."""
    n, gap, sig = fit["n_phases"], fit["max_gap_deg"], fit["significance"]
    return checks([
        (n >= min_points, f"{n} phases, need {min_points}", Q.UNRESOLVED),
        (gap <= max_gap_deg, f"the phases leave a gap of {gap:.0f} deg on the circle (> {max_gap_deg:.0f})", Q.SHAPE),
        (np.isfinite(sig) and sig >= min_sig, f"no resolved fringe: amplitude / error = {sig:.1f} < {min_sig:g}",
         Q.NOISE),
    ])


def assess_phase_fringe(phase_deg, y, **limits) -> PhaseFringeFit:
    """fit_phase_fringe and check_phase_fringe with ``PHASE_FRINGE_TRUST``: the trust rule of the cavity-mode Ramsey
    phase sweep."""
    r = fit_phase_fringe(phase_deg, y)
    return judge(r, check_phase_fringe(r, **{**PHASE_FRINGE_TRUST, **limits})) if r["ok"] else r
