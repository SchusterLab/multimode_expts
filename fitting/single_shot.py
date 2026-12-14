"""Trust rule of a g/e single-shot histogram (``HistogramExperiment``): are the two readout blobs separated?

``assess_single_shot(ig, qg, ie, qe)`` takes the I/Q shots of the qubit prepared in g and in e (one read per shot:
the final reads after any pre-selection, as ``fitting.fit_display_classes.Histogram`` leaves them in
``data['Ig_rot']`` etc.). It rotates the plane so that the g -> e line (between the shot medians) lies along +I,
and measures:
  separation_widths = |median(e) - median(g)| along that line / the mean robust width (1.4826 MAD) of the blobs;
  the threshold on the rotated I that maximises the fidelity F = 1 - P(e|g) - P(g|e), and P(e|g), P(g|e) there.

ok needs (the first-shot rule of guan's autocal, ``_ss_eval``, which passed the readout calibrations on the device):
  separation_widths >= min_sep (3): the blobs stand apart;
  P(g|g) >= min_assign and P(e|e) >= min_assign (0.7): the pi pulse and the readout put most shots where they belong;
  F >= min_fid (0.75): guan 2026-12-13: the bf5 readout is very stable (stored runs F = 0.86-0.96); a fidelity
  below about 0.7-0.8 usually means something is wrong;
  F < max_fid (0.9995): a perfect assignment of thousands of shots is not physical (duplicated or synthetic data).
  (autocal also asked P(e|g) > 0 and P(g|e) > 0; with pre-selection or a cold qubit one of them can be 0 in a few
  thousand shots, so only the two together are refused here.)
The floor is lower than autocal's final-shot gate (F > 0.85), which protects a calibration step; pass
min_fid=None to judge separation only (for example to characterise a poor readout on purpose).

numpy only; never raises (ok False and a reason instead). No labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting.quality import NAN, first_failure

KEYS = ("fidelity", "threshold", "angle_deg", "separation", "separation_widths", "sigma_g", "sigma_e",
        "p_e_given_g", "p_g_given_e", "n_g", "n_e")


def _fail(reason, **extra):
    out = dict(ok=False, reason=reason, **{k: NAN for k in KEYS})
    out.update(extra)
    return out


def _robust_sigma(v):
    s = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    return s if s > 0 else float(np.std(v))


def best_threshold(g, e):
    """-> (threshold, fidelity, P(e|g), P(g|e)) for 1D values where e lies above g: the cut between sorted values
    that maximises 1 - P(e|g) - P(g|e)."""
    g, e = np.sort(np.asarray(g, float)), np.sort(np.asarray(e, float))
    cuts = np.unique(np.concatenate([g, e]))
    cuts = np.concatenate([[cuts[0] - 1.0], (cuts[1:] + cuts[:-1]) / 2, [cuts[-1] + 1.0]])
    p_eg = 1.0 - np.searchsorted(g, cuts, side="right") / g.size        # g shots above the cut
    p_ge = np.searchsorted(e, cuts, side="right") / e.size              # e shots at or below the cut
    k = int(np.argmax(1.0 - p_eg - p_ge))
    return float(cuts[k]), float(1.0 - p_eg[k] - p_ge[k]), float(p_eg[k]), float(p_ge[k])


def assess_single_shot(ig, qg, ie, qe, *, min_sep=3.0, min_assign=0.7, min_fid=0.75, max_fid=0.9995, min_shots=50):
    """Separation of the g and e single-shot blobs. Returns a flat dict (module doc): ok, reason, fidelity,
    threshold (on I rotated by -angle_deg, ADC units, the same frame as the input), angle_deg (of the g -> e line
    in the input frame), separation (ADC units), separation_widths, sigma_g, sigma_e, p_e_given_g, p_g_given_e,
    n_g, n_e."""
    try:
        zg = np.asarray(ig, float).ravel() + 1j * np.asarray(qg, float).ravel()
        ze = np.asarray(ie, float).ravel() + 1j * np.asarray(qe, float).ravel()
    except (TypeError, ValueError):
        return _fail("shots are not numeric")
    if zg.size < min_shots or ze.size < min_shots:
        return _fail(f"{zg.size} g and {ze.size} e shots, need at least {min_shots} each", n_g=zg.size, n_e=ze.size)
    if not (np.all(np.isfinite(zg)) and np.all(np.isfinite(ze))):
        return _fail("non-finite shots", n_g=zg.size, n_e=ze.size)
    cg = np.median(zg.real) + 1j * np.median(zg.imag)
    ce = np.median(ze.real) + 1j * np.median(ze.imag)
    sep = float(abs(ce - cg))
    if sep == 0:
        return _fail("g and e blobs have the same centre", n_g=zg.size, n_e=ze.size)
    angle = float(np.angle(ce - cg))
    rot = np.exp(-1j * angle)
    g_rot, e_rot = (zg * rot).real, (ze * rot).real
    sg, se = _robust_sigma(g_rot), _robust_sigma(e_rot)
    width = 0.5 * (sg + se)
    sep_w = sep / width if width > 0 else float("inf")
    thr, fid, p_eg, p_ge = best_threshold(g_rot, e_rot)
    out = dict(ok=False, reason="", fidelity=fid, threshold=thr, angle_deg=float(np.degrees(angle)), separation=sep,
               separation_widths=float(sep_w), sigma_g=float(sg), sigma_e=float(se), p_e_given_g=p_eg,
               p_g_given_e=p_ge, n_g=int(zg.size), n_e=int(ze.size))
    out["reason"] = first_failure([
        (sep_w >= min_sep, f"blobs not separated: {sep_w:.1f} widths < {min_sep}"),
        (1 - p_eg >= min_assign, f"P(g|g) = {1 - p_eg:.2f} < {min_assign}"),
        (1 - p_ge >= min_assign, f"P(e|e) = {1 - p_ge:.2f} < {min_assign} (pi pulse or readout)"),
        (min_fid is None or fid >= min_fid, f"fidelity {fid:.3f} < {min_fid} (readout or pi pulse off)"),
        (fid < max_fid,
         f"assignment too perfect to be physical (F = {fid:.4f}, P(e|g) = {p_eg:.4f}, P(g|e) = {p_ge:.4f})"),
    ])
    out["ok"] = not out["reason"]
    return out
