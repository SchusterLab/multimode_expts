"""The fitting contract: how every estimator in ``fitting/`` takes data and gives a result.

An estimator is a pure function ``fit_<thing>(x, y, **known) -> dict``. The result is a flat dict:

- ``ok`` (bool): the fit converged and gave finite values and errors. ``reason`` (str): why not; empty when ok.
- ``rule`` (str): the name of the estimator, for messages.
- named physics values and their standard errors as ``<name>`` / ``<name>_err`` pairs (floats; labdev indexes every
  float of a run's result into its ``quantities`` table). The names of the model parameters are physics names
  (``T1``, ``f0``, ``freq``), so the same keys serve the physics and the curve.
- ``model`` (str): the name of the model curve in ``fitting.models.MODELS`` ('' when the estimator has no curve).
  ``curve(result, x)`` draws it from the parameters in the result.
- ``snr``: |feature amplitude| / rms of the fit residuals; ``chi2_red``: the residual variance divided by the white
  noise variance of the data (from second differences, ``quality.noise_sigma``) or by ``sigma**2`` when the point
  error is known. About 1 when the model describes the data down to the noise.
- ``n_points`` (int): the number of points that were fitted.

A check is separate from a fit: ``check_<thing>(fit, x, y, **limits) -> str`` reads the fit dict and the data shape
(start level, sampling, whether the fit sits on the visible feature) and gives the reason of the first failed test
('' when all pass). ``judge(fit, reason)`` combines the two into one verdict. The trust rules of the Experiments and
the checks of autocal use the same check functions with their own limits.

Estimators never raise on bad data (NaN, too few points, flat data, a failed fit): they return ok False and a reason.
They never import labdev.

How to write an estimator (see ``docs/labdev/fitting-contract.md``):

1. Declare the result keys as a ``TypedDict`` that extends ``Estimate``.
2. ``x, y, why = finite_xy(x, y, min_points)``; on ``why`` return ``failed(Keys, rule, why)``.
3. ``fit, why = fit_model("<model>", x, y, starts=[{...}, ...], fixed={...}, bounds={...})``: lmfit with named
   parameters, the lowest residual of the starts wins.
4. ``out = from_fit(Keys, rule, fit, x, y, amp=<feature amplitude>)`` fills the parameters, their errors, snr,
   chi2_red and n_points; add the derived values (``fit.propagate`` gives their errors).
"""
from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass, field
from collections.abc import Callable, Iterable
from typing import TypedDict, get_type_hints

import numpy as np

from fitting.models import MODELS
from fitting.quality import first_failure, noise_sigma, snr

NAN = float("nan")


class Estimate(TypedDict, total=False):
    """Keys that every estimator result has."""
    ok: bool
    reason: str
    rule: str
    model: str
    snr: float
    chi2_red: float
    n_points: int


def result_keys(keys: type) -> dict[str, type]:
    """{key: type} of a result TypedDict (with the inherited keys)."""
    return get_type_hints(keys)


def failed(keys: type, rule: str, reason: str, **extra) -> dict:
    """A result with ok False and ``reason``: every float key NaN, ints 0, bools False, strings ''."""
    blank = {bool: False, str: "", int: 0, float: NAN}
    out = {k: blank.get(t, NAN) for k, t in result_keys(keys).items()}
    out.update(ok=False, reason=reason, rule=rule)
    out.update(extra)
    return out


def finite_xy(x, y, min_points=5):
    """-> (x, y, '') as float arrays, or (None, None, reason) when they cannot be fitted."""
    try:
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    except (TypeError, ValueError):
        return None, None, "x or y is not numeric"
    if x.size != y.size:
        return None, None, f"x has {x.size} points, y has {y.size}"
    if x.size < min_points:
        return None, None, f"{x.size} points, need at least {min_points}"
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None, None, "non-finite values in x or y"
    if np.ptp(y) == 0:
        return None, None, "y is constant (no signal)"
    if np.ptp(x) == 0:
        return None, None, "x is constant"
    return x, y, ""


def model_params(model: str) -> list[str]:
    """The parameter names of a model in ``fitting.models.MODELS`` (without x)."""
    return list(inspect.signature(MODELS[model]).parameters)[1:]


@dataclass
class Fit:
    """The best fit of ``fit_model``: every model parameter by name (fitted and fixed), the standard errors (NaN for
    a fixed parameter or without a covariance), and the covariance of the varied parameters."""
    model: str
    values: dict[str, float]
    errors: dict[str, float]
    var_names: tuple[str, ...] = ()
    covar: np.ndarray | None = None
    yfit: np.ndarray = field(default_factory=lambda: np.empty(0))
    ssr: float = NAN
    nfree: int = 0

    def __call__(self, x):
        """The fitted curve at x."""
        return MODELS[self.model](np.asarray(x, float), **self.values)

    def propagate(self, fn: Callable[..., float]) -> float:
        """Standard error of fn(**values) by linear propagation through the covariance (central differences)."""
        if self.covar is None or not self.var_names:
            return NAN
        f0 = fn(**self.values)
        if not np.isfinite(f0):
            return NAN
        g = np.zeros(len(self.var_names))
        for i, n in enumerate(self.var_names):
            v, e = self.values[n], self.errors.get(n, NAN)
            h = 1e-4 * e if np.isfinite(e) and e > 0 else 1e-7 * max(abs(v), 1e-12)
            g[i] = (fn(**{**self.values, n: v + h}) - fn(**{**self.values, n: v - h})) / (2 * h)
        var = float(g @ self.covar @ g)
        return float(np.sqrt(var)) if np.isfinite(var) and var >= 0 else NAN


def _start_inside(v, lo, hi):
    """A start value strictly inside (lo, hi): the midpoint when it is outside and both bounds are finite."""
    v = float(v)
    if lo < v < hi:
        return v
    if np.isfinite(lo) and np.isfinite(hi):
        return 0.5 * (lo + hi)
    if np.isfinite(lo):
        return lo + max(1e-6 * abs(lo), 1e-12)
    return hi - max(1e-6 * abs(hi), 1e-12)


def fit_model(model: str, x, y, starts: Iterable[dict], *, fixed: dict | None = None,
              bounds: dict | None = None) -> tuple[Fit | None, str]:
    """Least-squares fit (lmfit; Levenberg-Marquardt without bounds, trust-region reflective with native bounds, as
    scipy's curve_fit) of ``fitting.models.MODELS[model]`` from each start; the start with the lowest residual sum of squares wins. starts: dicts {param: value} for the
    varied parameters; fixed: {param: value} held fixed; bounds: {param: (lo, hi)}. Errors are scaled by the
    reduced chi-square (as scipy's curve_fit does), so they hold when the point error is not known.
    -> (Fit, '') or (None, reason). Never raises on bad data."""
    import lmfit

    fixed, bounds = dict(fixed or {}), dict(bounds or {})
    x, y = np.asarray(x, float), np.asarray(y, float)
    names = model_params(model)
    lm = lmfit.Model(MODELS[model], independent_vars=["x"])
    # scipy curve_fit's choice: Levenberg-Marquardt without bounds, trust-region reflective with bounds
    bounded = any(np.isfinite(v).any() for n, v in bounds.items() if n not in fixed)
    method = "least_squares" if bounded else "leastsq"
    nvar = len([n for n in names if n not in fixed])
    # scipy's own step and evaluation limits (lmfit's leastsq defaults to a 1e-5 relative difference step, which
    # takes an ill-conditioned model such as the hanger to another optimum)
    fit_kws = (dict(max_nfev=10000) if bounded else
               dict(max_nfev=200 * (nvar + 1), fit_kws=dict(epsfcn=None, ftol=1.49012e-8, xtol=1.49012e-8)))
    best, best_ssr, why = None, np.inf, "fit did not converge from any start"
    for start in starts:
        params = lm.make_params()
        for n in names:
            if n in fixed:
                params[n].set(value=float(fixed[n]), vary=False)
            else:
                lo, hi = bounds.get(n, (-np.inf, np.inf))
                params[n].set(value=_start_inside(start[n], lo, hi), min=lo, max=hi, vary=True)
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                r = lm.fit(y, params, x=x, method=method, **fit_kws)
        except Exception as e:     # noqa: BLE001 - an estimator reports, it does not raise
            why = f"fit failed: {type(e).__name__}: {e}"
            continue
        vals = {n: float(r.params[n].value) for n in names}
        if not r.success or getattr(r, "aborted", False) or not np.all(np.isfinite(list(vals.values()))):
            why = f"fit did not converge: {r.message}"
            continue
        ssr = float(np.sum(np.asarray(r.residual, float) ** 2))
        if np.isfinite(ssr) and ssr < best_ssr:
            best, best_ssr = (r, vals), ssr
    if best is None:
        return None, why
    r, vals = best
    var_names = tuple(r.var_names)
    if bounded:
        covar = _covariance(getattr(r, "jac", None), best_ssr, x.size)
    else:      # leastsq: lmfit's covariance (MINPACK's, as curve_fit), already scaled by the reduced chi-square
        covar = None if r.covar is None else np.asarray(r.covar, float)
    errs = {n: NAN for n in names}
    if covar is not None and np.all(np.isfinite(covar)):
        for i, n in enumerate(var_names):
            v = covar[i, i]
            errs[n] = float(np.sqrt(v)) if v >= 0 else NAN
    else:
        covar = None
    return Fit(model=model, values=vals, errors=errs, var_names=var_names, covar=covar,
               yfit=np.asarray(r.best_fit, float), ssr=best_ssr, nfree=int(x.size - len(var_names))), ""


def _covariance(jac, ssr, n):
    """Covariance of the varied parameters from the Jacobian at the optimum, as scipy's curve_fit computes it: the
    Moore-Penrose inverse of J^T J (singular values below eps max(J.shape) s_max dropped, so a direction the data do
    not constrain does not spoil the others), scaled by the reduced chi-square ssr / (n - p). None without a
    Jacobian or with no degrees of freedom."""
    if jac is None:
        return None
    jac = np.atleast_2d(np.asarray(jac, float))
    p = jac.shape[1]
    if n <= p or not np.all(np.isfinite(jac)):
        return None
    _, s, vt = np.linalg.svd(jac, full_matrices=False)
    keep = s > np.finfo(float).eps * max(jac.shape) * s[0]
    s, vt = s[keep], vt[keep]
    return (vt.T / s ** 2) @ vt * (ssr / (n - p))


def chi2_red(y, yfit, nfree, sigma=None) -> float:
    """Residual variance / noise variance: sigma given (the point error), else the white noise of y
    (``noise_sigma``). NaN when it cannot be computed."""
    y, yfit = np.asarray(y, float), np.asarray(yfit, float)
    s = noise_sigma(y) if sigma is None else float(sigma)
    if nfree <= 0 or not (np.isfinite(s) and s > 0):
        return NAN
    return float(np.sum((y - yfit) ** 2) / nfree / s ** 2)


def from_fit(keys: type, rule: str, fit: Fit, x, y, amp: float, sigma=None, **extra) -> dict:
    """A result from a fit: ok True, the model name, every model parameter and its error, snr (feature amplitude
    ``amp`` over the residual rms), chi2_red, n_points, then ``extra``. Keys of ``keys`` that are not set are
    blank (``failed``)."""
    out = failed(keys, rule, "")
    out.update(ok=True, reason="", model=fit.model, n_points=int(np.size(x)))
    for n, v in fit.values.items():
        out[n] = v
        out[f"{n}_err"] = fit.errors[n]
    out["snr"] = snr(y, fit.yfit, amp)
    out["chi2_red"] = chi2_red(y, fit.yfit, fit.nfree, sigma)
    out.update(extra)
    return out


def judge(result: dict, reason: str) -> dict:
    """The result with the verdict of a check: ok stays True only when the check passed (reason ''); a failed fit
    keeps its own reason."""
    if result.get("ok") and reason:
        result["ok"], result["reason"] = False, reason
    return result


def checks(tests) -> str:
    """The reason of the first failed test of [(passed, reason)], or '' (a check function's return value)."""
    return first_failure(tests)


def curve(result: dict, x) -> np.ndarray:
    """The model curve of a result at x (NaN when the result has no model or no finite parameters)."""
    x = np.asarray(x, float)
    name = result.get("model") or ""
    if name not in MODELS:
        return np.full(x.shape, NAN)
    kw = {n: result[n] for n in model_params(name) if n in result}
    if not all(np.isfinite(float(v)) for v in kw.values()):
        return np.full(x.shape, NAN)
    with np.errstate(all="ignore"):
        return np.asarray(MODELS[name](x, **kw), float)


def result_scalars(result: dict, prefix: str) -> dict:
    """The h5-safe numbers of a result, for an Experiment's data dict: every public int / float / bool value as
    float, with ``prefix`` (``ok`` becomes ``<prefix>ok`` = 1.0 or 0.0). Strings and private ``_`` keys are left out
    (slab's save_data writes every value as an array)."""
    out = {}
    for k, v in result.items():
        if k.startswith("_") or isinstance(v, str):
            continue
        if isinstance(v, (bool, np.bool_, int, float, np.integer, np.floating)):
            out[prefix + k] = float(v)
    return out
