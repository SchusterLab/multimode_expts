"""The acceptance test of the storage calibration: the sequential readout calibration and the many-body Rabi walk of
n photons from M1 into the storage modes (autocal phase ``acceptance``; ``MultiParityConfusionMatrixSequential`` and
``FockPopulationSequentialReadout`` Experiments). The physics of the test: ``experiments/autocal/_walk.py``.

``fit_readout_confusion(mats)``: the confusion matrices C[prepared, measured, read step] of Fock 0..3 prepared in
each read mode. No fit: per photon number k the readout fidelity P(k|k), the worst over the read steps
(``fidelity_n0`` .. ``fidelity_n3``), the smallest diagonal element, the largest condition number. The error of a
diagonal element is binomial when the shot count per prepared state is given.
``check_readout_confusion(fit)``: every diagonal element >= ``min_diag`` (0.5; 12-01: worst 0.59, for the last
storage read) and every condition number < ``max_cond`` (5).

``fit_walk(t, n_mean, model, n, couplings)``: the readout-corrected mean photon numbers (time, modes; M1 first)
against the closed central-boson model, inside the window t <= 1 / (g sqrt(N_stor)) (about the first two M1
revivals; later loss, dephasing and disorder matter). Values: m1_min and model_m1_min (the depth of the first M1
dip), m1_rms (rms of M1 - model, over n), spread (rms over time of the standard deviation across the storages; the
model gives identical storage traces), stor_mean_rms, total_mean, and ``fidelity``: the overlap sum_k sqrt(p_k q_k)
of the measured and the model distribution of the photons over the modes (p_k = n_k / sum n), averaged over the
window (1 for a walk that follows the model; recorded, not tested).
``check_walk(fit)``: the photons leave M1 (m1_min < (n + model_m1_min) / 2: half of the model's first dip, 12-11
JOB-20261211-00047), M1 follows the model (m1_rms <= 0.15) and the storages move together (spread <= 0.10). On
jonginn's good walk JOB-20261201-00004 (n = 3, 1000 reps): 0.077 and 0.055; in the model a 10 kHz Floquet frequency
error on one storage gives a spread of 0.084, 20 kHz an M1 rms of 0.085.

Never raises (ok False and a reason instead); no labdev import.
"""
from __future__ import annotations

import numpy as np

from fitting import quality as Q
from fitting.contract import Estimate, checks, failed

CONFUSION_AUTOCAL = dict(min_diag=0.5, max_cond=5.0)
WALK_AUTOCAL = dict(m1_rms=0.15, spread=0.10)


class ConfusionFit(Estimate, total=False):
    min_diagonal: float
    max_condition: float
    worst_step: int
    fidelity_n0: float
    fidelity_n0_err: float
    fidelity_n1: float
    fidelity_n1_err: float
    fidelity_n2: float
    fidelity_n2_err: float
    fidelity_n3: float
    fidelity_n3_err: float
    steps: int


class WalkFit(Estimate, total=False):
    n: int
    window_us: float
    window_points: int
    m1_min: float
    model_m1_min: float
    m1_rms: float
    spread: float
    stor_mean_rms: float
    total_mean: float
    fidelity: float


def fit_readout_confusion(mats, shots=None) -> ConfusionFit:
    """Readout fidelities of a sequential confusion calibration (module doc). mats: [prepared, measured, step];
    shots: the shot count per prepared state (for the binomial errors), optional. ``_diagonals`` [step, k] and
    ``_conditions`` [step] hold the per-step numbers."""
    rule = "readout confusion"
    try:
        m = np.asarray(mats, float)
    except (TypeError, ValueError):
        return failed(ConfusionFit, rule, "matrices are not numeric")
    if m.ndim != 3 or m.shape[0] != m.shape[1] or m.shape[0] < 2:
        return failed(ConfusionFit, rule, f"no calibration matrices (shape {m.shape})")
    if not np.all(np.isfinite(m)):
        return failed(ConfusionFit, rule, "non-finite calibration matrices")
    diag = np.array([np.diag(m[:, :, s]) for s in range(m.shape[2])])           # [step, k]
    cond = np.array([np.linalg.cond(m[:, :, s]) for s in range(m.shape[2])])
    out = failed(ConfusionFit, rule, "", _diagonals=diag, _conditions=cond)
    out.update(ok=True, min_diagonal=float(diag.min()), max_condition=float(cond.max()),
               worst_step=int(np.argmin(diag.min(axis=1))), steps=int(m.shape[2]), n_points=int(m.size),
               snr=np.nan, chi2_red=np.nan)
    for k in range(min(4, m.shape[0])):
        f = float(diag[:, k].min())
        out[f"fidelity_n{k}"] = f
        out[f"fidelity_n{k}_err"] = float(np.sqrt(f * (1 - f) / shots)) if shots else np.nan
    return out


def check_readout_confusion(fit: dict, *, min_diag=0.5, max_cond=5.0) -> str:
    """The check of a readout calibration (module doc): '' or the reason."""
    d, c = fit["min_diagonal"], fit["max_condition"]
    return checks([
        (d >= min_diag, f"readout step {fit['worst_step']} diagonal {d:.2f} < {min_diag}", Q.READOUT),
        (c < max_cond, f"condition number {c:.1f} >= {max_cond}", Q.READOUT),
    ])


def window_us(couplings_MHz, n_stor) -> float:
    """1 / (g sqrt(N_stor)): the star's bright-mode frequency is g sqrt(N_stor); about two M1 revivals."""
    return 1.0 / (float(np.mean(couplings_MHz)) * np.sqrt(n_stor))


def fit_walk(time_us, n_mean, model, n, couplings_MHz) -> WalkFit:
    """The pass-rule numbers of a walk (module doc). n_mean, model: [time, modes] with M1 first, then the
    storages."""
    rule = "acceptance walk"
    try:
        t = np.asarray(time_us, float).ravel()
        m = np.asarray(n_mean, float)
        p = np.asarray(model, float)
        g = np.asarray(couplings_MHz, float).ravel()
    except (TypeError, ValueError):
        return failed(WalkFit, rule, "time, data or model is not numeric", n=int(n))
    if m.ndim != 2 or m.shape != p.shape or m.shape[0] != t.size or m.shape[1] < 2:
        return failed(WalkFit, rule, f"data {m.shape} and model {p.shape} do not match {t.size} times", n=int(n))
    if not (np.all(np.isfinite(m)) and np.all(np.isfinite(p)) and g.size and np.all(g > 0)):
        return failed(WalkFit, rule, "non-finite data or model, or no couplings", n=int(n))
    tw = window_us(g, m.shape[1] - 1)
    w = t <= tw
    if w.sum() < 3:
        return failed(WalkFit, rule, f"{int(w.sum())} points inside the window ({tw:.3g} us)", n=int(n))
    with np.errstate(divide="ignore", invalid="ignore"):
        pm = np.clip(m[w], 0, None) / np.clip(m[w], 0, None).sum(1, keepdims=True)
        pp = np.clip(p[w], 0, None) / np.clip(p[w], 0, None).sum(1, keepdims=True)
        fid = float(np.nanmean(np.sum(np.sqrt(pm * pp), axis=1)))
    out = failed(WalkFit, rule, "")
    out.update(ok=True, n=int(n), window_us=tw, window_points=int(w.sum()),
               m1_min=float(np.min(m[w, 0])), model_m1_min=float(np.min(p[w, 0])),
               m1_rms=float(np.sqrt(np.mean((m[w, 0] - p[w, 0]) ** 2)) / n),
               spread=float(np.sqrt(np.mean(np.var(m[w, 1:], axis=1)))),
               stor_mean_rms=float(np.sqrt(np.mean((m[w, 1:].mean(1) - p[w, 1:].mean(1)) ** 2)) / n),
               total_mean=float(np.mean(m[w].sum(1))), fidelity=fid, n_points=int(w.sum() * m.shape[1]),
               snr=np.nan, chi2_red=np.nan)
    return out


def check_walk(fit: dict, *, m1_rms=0.15, spread=0.10) -> str:
    """The pass rule of a walk (module doc): '' or the reason."""
    n = fit["n"]
    limit = (n + fit["model_m1_min"]) / 2
    return checks([
        (fit["m1_min"] < limit, f"the photons do not leave M1 (min <n_M1> {fit['m1_min']:.2f} >= {limit:.2f})",
         Q.SHAPE),
        (fit["m1_rms"] <= m1_rms, f"M1 does not follow the model (rms/n {fit['m1_rms']:.3f} > {m1_rms})", Q.SHAPE),
        (fit["spread"] <= spread, f"the storages do not move together (spread {fit['spread']:.3f} > {spread})",
         Q.SHAPE),
    ])
