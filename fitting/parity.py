"""Parity measurements of the manipulate mode M1: the parity revival time and the displacement scale (gain to
alpha), with their checks. The M1 frequency from parity spectroscopy (``ParityFreqExperiment``) is a Lorentzian line:
``fitting.spectroscopy.fit_lorentzian`` (f0 = the M1 frequency).

``fit_parity_revival(t, y)`` (``ParityDelayExperiment`` with one photon in M1, autocal ``manipulate.revival_time``):
qubit pi/2, wait t, pi/2. With |1> in M1 the qubit phase turns at the dispersive shift chi, so the signal oscillates
at freq = |chi| (MHz) and the parity map is ready at the revival time, the first extremum opposite to the start: the
pi length of a decaying-sine fit (``fitting.rabi.fit_length_rabi``, last point left out). Keys: revival_time,
chi (= freq; the sign is not seen) with errors, and the length Rabi keys (pi_length = revival_time) so that
``fitting.rabi.check_rabi`` checks it.

``fit_vacuum_width(gain, parity)`` (``ParityGainExperiment``, autocal ``manipulate.gain_to_alpha``): the parity of
vacuum displaced by alpha = gain_to_alpha x gain is offset + contrast exp(-2 |alpha|^2)
(``fitting.models.vacuum_parity``). The fit holds the offset at 0 (autocal 10-20: |offset| <= 0.004 measured; a free
offset trades with the width on the one-sided scan 0..4480: 0.6 % instead of 1.0 % error at 41 x 2000 shots, at a
bias of about 0.37 % per 0.003 of offset); a second fit with the offset free gives ``offset_free`` and
``gain_to_alpha_offset_free`` as a test. contrast is the alpha scale (the parity at zero displacement).

``check_vacuum_width(fit)`` (autocal ``_parity_gain_eval``): gain_to_alpha_err / gain_to_alpha < ``max_rel_err``
(1.5 %), contrast inside ``contrast_range`` (0.85, 1.05), |offset_free| < ``max_offset`` (0.05; 10-20: +0.027 at 500
reps on 0..4480).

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
from fitting.rabi import LengthRabiFit, check_rabi, fit_length_rabi

REVIVAL_AUTOCAL = dict(min_snr=4.0, margin=0.03, max_start_dev_deg=None)
REVIVAL_TRUST = dict(min_snr=4.0, margin=0.03, max_start_dev_deg=30.0)
VACUUM_AUTOCAL = dict(max_rel_err=0.015, contrast_range=(0.85, 1.05), max_offset=0.05)
VACUUM_TRUST = VACUUM_AUTOCAL


class ParityRevivalFit(LengthRabiFit, total=False):
    revival_time: float
    revival_time_err: float
    chi: float
    chi_err: float


def fit_parity_revival(t, y, *, start: dict | None = None, drop_last=True) -> ParityRevivalFit:
    """Parity revival time and |chi| (module doc). t in us; start: decaying-sine start values (missing ones
    guessed)."""
    r = fit_length_rabi(t, y, start=start, drop_last=drop_last)
    out = dict(r, rule="parity revival", revival_time=r["pi_length"], revival_time_err=r["pi_length_err"],
               chi=r["freq"], chi_err=r["freq_err"])
    return out


def assess_parity_revival(t, y, *, start: dict | None = None, **limits) -> ParityRevivalFit:
    """fit_parity_revival and check_rabi with ``REVIVAL_TRUST``."""
    r = fit_parity_revival(t, y, start=start)
    return judge(r, check_rabi(r, **{**REVIVAL_TRUST, **limits})) if r["ok"] else r


class VacuumWidthFit(Estimate, total=False):
    gain_to_alpha: float
    gain_to_alpha_err: float
    contrast: float
    contrast_err: float
    offset: float
    rms: float
    offset_free: float
    offset_free_err: float
    gain_to_alpha_offset_free: float


def fit_vacuum_width(gain, parity, *, g2a_start=None) -> VacuumWidthFit:
    """gain_to_alpha and the contrast (alpha scale) from the vacuum parity against the displacement gain (module doc).
    g2a_start: a start value of gain_to_alpha (default: the width at which the parity falls to half its first value).
    rms: the rms of the residuals of the fixed-offset fit."""
    rule = "vacuum width"
    x, y, why = finite_xy(gain, parity, min_points=5)
    if why:
        return failed(VacuumWidthFit, rule, why)
    if g2a_start is None or not np.isfinite(g2a_start) or g2a_start <= 0:
        half = np.flatnonzero(y < 0.5 * y[np.argmin(np.abs(x))])
        xh = abs(float(x[half[0]])) if half.size and x[half[0]] != 0 else float(np.ptp(x)) / 2
        g2a_start = np.sqrt(np.log(2) / 2) / xh             # exp(-2 (g x)^2) = 1/2
    g0, c0 = float(g2a_start), float(y[np.argmin(np.abs(x))])
    fit, why = fit_model("vacuum_parity", x, y, [dict(contrast=c0, gain_to_alpha=g0)], fixed=dict(offset=0.0))
    if fit is None:
        return failed(VacuumWidthFit, rule, why)
    fit.values["gain_to_alpha"] = abs(fit.values["gain_to_alpha"])
    free, _ = fit_model("vacuum_parity", x, y, [dict(offset=0.0, contrast=c0, gain_to_alpha=fit.values["gain_to_alpha"])])
    out = from_fit(VacuumWidthFit, rule, fit, x, y, amp=fit.values["contrast"],
                   rms=float(np.sqrt(fit.ssr / max(1, fit.nfree))))
    out.pop("offset_err", None)
    if free is not None:
        out.update(offset_free=free.values["offset"], offset_free_err=free.errors["offset"],
                   gain_to_alpha_offset_free=abs(free.values["gain_to_alpha"]))
    if not np.isfinite(out["gain_to_alpha_err"]):
        out.update(ok=False, reason="fit did not converge (no error on gain_to_alpha)")
    return out


def check_vacuum_width(fit: dict, *, max_rel_err=0.015, contrast_range=(0.85, 1.05), max_offset=0.05) -> str:
    """The check of a vacuum-width fit (module doc): '' or the reason of the first failed test."""
    g, ge, c, o = fit["gain_to_alpha"], fit["gain_to_alpha_err"], fit["contrast"], fit["offset_free"]
    rel = ge / g if g > 0 else np.inf
    return checks([
        (rel < max_rel_err, f"g2a fit error {100 * rel:.2f} % >= {100 * max_rel_err} %", Q.NOISE),
        (contrast_range[0] < c < contrast_range[1], f"contrast {c:.3f} outside {tuple(contrast_range)}", Q.SHAPE),
        (np.isfinite(o) and abs(o) < max_offset, f"offset of the free fit {o:+.3f} (|o| >= {max_offset})", Q.SHAPE),
    ])


def assess_vacuum_width(gain, parity, *, g2a_start=None, **limits) -> VacuumWidthFit:
    """fit_vacuum_width and check_vacuum_width with ``VACUUM_TRUST``."""
    r = fit_vacuum_width(gain, parity, g2a_start=g2a_start)
    return judge(r, check_vacuum_width(r, **{**VACUUM_TRUST, **limits})) if r["ok"] else r
