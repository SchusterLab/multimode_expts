"""Shot classification and the few fits the converted experiments need.

Fits return Strumento's ``FitResult`` (params, stderr, derived, success), so an experiment's
output has one shape whichever fitter made it.
"""

from __future__ import annotations

import lmfit
import numpy as np
from strumento.core.fitters import FitResult


def p_excited(iq: np.ndarray, threshold: float, *, excited_high: bool = True, mask=None) -> np.ndarray:
    """P(e) over the shot axis (axis 0) of an ``(reps, ..., 2)`` lane; ``mask`` keeps shots."""
    i = np.asarray(iq)[..., 0]
    e = (i >= threshold) if excited_high else (i < threshold)
    if mask is None:
        return e.mean(axis=0)
    m = np.broadcast_to(mask, e.shape)
    return (e & m).sum(axis=0) / np.maximum(m.sum(axis=0), 1)


def nearest(iq: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Label each shot with the index of the nearest blob centre."""
    d = np.linalg.norm(np.asarray(iq)[..., None, :] - centres, axis=-1)
    return d.argmin(axis=-1)


def populations(labels: np.ndarray, n_states: int, mask=None) -> np.ndarray:
    """``(reps, ...)`` labels -> ``(..., n_states)`` populations over the shot axis."""
    onehot = labels[..., None] == np.arange(n_states)
    if mask is None:
        return onehot.mean(axis=0)
    m = np.broadcast_to(mask, labels.shape)[..., None]
    return (onehot & m).sum(axis=0) / np.maximum(m.sum(axis=0), 1)


def _result(out: lmfit.model.ModelResult, derived: dict) -> FitResult:
    params = {k: float(v.value) for k, v in out.params.items()}
    stderr = {k: float(v.stderr) if v.stderr is not None else float("nan") for k, v in out.params.items()}
    return FitResult(params=params, stderr=stderr, derived=derived, success=bool(out.success))


def fit_peak(x, y) -> FitResult:
    """Gaussian peak on an offset; ``derived["centre"]`` with its stderr."""
    x, y = np.asarray(x, float), np.asarray(y, float)

    def g(x, offset, amp, centre, width):
        return offset + amp * np.exp(-0.5 * ((x - centre) / width) ** 2)

    model = lmfit.Model(g)
    pars = model.make_params(offset=float(y.min()), amp=float(np.ptp(y)) or 1.0,
                             centre=float(x[np.argmax(y)]), width=float(np.ptp(x)) / 6 or 1.0)
    pars["width"].set(min=float(np.min(np.abs(np.diff(x)))) / 2 if x.size > 1 else 1e-9)
    out = model.fit(y, pars, x=x)
    c = out.params["centre"]
    inside = x.min() <= c.value <= x.max()
    res = _result(out, {"centre": float(c.value),
                        "centre_stderr": float(c.stderr) if c.stderr is not None else float("nan")})
    res.success = res.success and inside
    return res


def fit_decay(t, y, *, offset: float | None = None) -> FitResult:
    """``offset + amp * exp(-t / tau)``; ``derived["tau"]``. Give ``offset`` to fix it: when the
    window is short against tau, a free offset and tau are degenerate."""
    t, y = np.asarray(t, float), np.asarray(y, float)

    def f(t, offset, amp, tau):
        return offset + amp * np.exp(-t / tau)

    model = lmfit.Model(f)
    pars = model.make_params(offset=float(y[-1]) if offset is None else offset,
                             amp=float(y[0] - (y[-1] if offset is None else offset)) or 1.0,
                             tau=float(np.ptp(t)) / 2 or 1.0)
    pars["tau"].set(min=1e-6)
    if offset is not None:
        pars["offset"].set(vary=False)
    out = model.fit(y, pars, t=t)
    tau = out.params["tau"]
    return _result(out, {"tau": float(tau.value),
                         "tau_stderr": float(tau.stderr) if tau.stderr is not None else float("nan")})
