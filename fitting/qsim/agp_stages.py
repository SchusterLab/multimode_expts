"""The AGP stages after the correlation, each with errors from bootstrap draws.

Spec: ``docs/qsim/dataset_stages.md``. The input of every function is a correlation C with
time on its last axis, and optionally its bootstrap draws (draw, ..., time): the draws of
``fitting.qsim.agp_metric.ensemble_agp_metric`` (``C1_samples``, ``C_metric_samples``).
A linear step (kernel integral, spectrum) is applied to each draw; the background fit is
done again on each draw. The error is the standard deviation over the draws (NaN with
fewer than two finite draws). So a scan file that keeps the draws gives errors for any new
cutoff, window or background start, without the single-shot labels.

- :func:`background_stage`: fit A exp(-rate t) for t >= start (the DC part damped by loss)
  and remove it: the connected part. The one background fit of the AGP analysis.
- :func:`spectrum_stage`: the one-sided spectral function (``cosine_transform_weights``).
- :func:`kernel_stage`: the AGP kernel integral at each cutoff (``agp_kernel_weights``).
"""
import warnings

import numpy as np

from fitting.qsim.agp import agp_kernel_weights, cosine_transform_weights, fit_exponential_background


def draw_error(draws):
    """-> the standard deviation over axis 0, ignoring NaN draws; NaN with < 2 finite draws."""
    draws = np.asarray(draws, dtype=float)
    if draws.shape[0] < 2:
        return np.full(draws.shape[1:], np.nan)
    finite = np.isfinite(draws).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        error = np.nanstd(draws, axis=0, ddof=1)
    return np.where(finite >= 2, error, np.nan)


MAX_DECAY_BEFORE_START = 3.


def background_fit(time_us, correlation, start_us, error=None):
    """Fit A exp(-rate t) for t >= ``start_us`` to each trace (time last). -> dict.

    ``amplitude``, ``rate_per_us``, ``valid`` (the shape of the leading axes): a fit is valid
    when it converges to finite values with 0 < rate * start_us <= ``MAX_DECAY_BEFORE_START``.
    The upper limit keeps the background anchored by the data: with a faster rate, the
    background has decayed before the fit window, A is an extrapolation that the data do not
    set, and a noisy draw can give any A (seen: 1e75). ``background`` and ``connected``
    (C minus the background) have the shape of C; both are NaN where the fit is not valid.
    Signed amplitudes are allowed (cross correlators). ``error`` weights the fit.
    """
    times = np.asarray(time_us, dtype=float)
    values = np.asarray(correlation, dtype=float)
    leading = values.shape[:-1]
    amplitude, rate = np.full(leading, np.nan), np.full(leading, np.nan)
    background = np.full(values.shape, np.nan)
    for index in np.ndindex(*leading):
        trace = values[index]
        if not np.isfinite(trace[times >= start_us]).all():
            continue
        weights = None if error is None else np.asarray(error, dtype=float)[index]
        if weights is not None and not (np.isfinite(weights[times >= start_us]).all()
                                        and np.all(weights[times >= start_us] > 0)):
            weights = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = fit_exponential_background(times, trace, weights, start_us)
        except (RuntimeError, ValueError):
            continue
        if np.isfinite([fit["amplitude"], fit["rate_per_us"]]).all() and 0 < fit["rate_per_us"] \
                and fit["rate_per_us"] * start_us <= MAX_DECAY_BEFORE_START:
            amplitude[index], rate[index] = fit["amplitude"], fit["rate_per_us"]
            background[index] = fit["amplitude"] * np.exp(-fit["rate_per_us"] * times)
    return dict(amplitude=amplitude, rate_per_us=rate, valid=np.isfinite(rate),
                background=background, connected=values - background)


def background_stage(time_us, correlation, draws=None, start_us=0., error=None):
    """The background fit of C and of each draw. -> dict.

    The keys of :func:`background_fit` for C, plus ``amplitude_err``, ``rate_per_us_err``,
    ``connected_err`` (over the draws whose fit is valid), ``connected_draws`` and
    ``valid_fraction`` (the fraction of draws with a valid fit). ``error`` weights the fit of
    C and of every draw alike.
    """
    result = background_fit(time_us, correlation, start_us, error)
    result["start_us"] = float(start_us)
    if draws is None or len(draws) == 0:
        shape = np.shape(correlation)
        result.update(amplitude_err=np.full(shape[:-1], np.nan),
                      rate_per_us_err=np.full(shape[:-1], np.nan),
                      connected_err=np.full(shape, np.nan),
                      connected_draws=np.empty((0, *shape)), valid_fraction=np.zeros(shape[:-1]))
        return result
    fits = [background_fit(time_us, draw, start_us, error) for draw in np.asarray(draws)]
    connected = np.stack([fit["connected"] for fit in fits])
    result.update(amplitude_err=draw_error([fit["amplitude"] for fit in fits]),
                  rate_per_us_err=draw_error([fit["rate_per_us"] for fit in fits]),
                  connected_err=draw_error(connected), connected_draws=connected,
                  valid_fraction=np.mean([fit["valid"] for fit in fits], axis=0))
    return result


def spectrum_stage(time_us, correlation, draws=None, frequency_khz=None, window="hann"):
    """-> (S, S_err) per kHz, frequency last: the one-sided spectrum of C and its draw error."""
    transform = cosine_transform_weights(time_us, np.asarray(frequency_khz) / 1000, window) / 1000
    values = np.asarray(correlation, dtype=float) @ transform.T
    if draws is None or len(draws) == 0:
        return values, np.full(values.shape, np.nan)
    return values, draw_error(np.asarray(draws, dtype=float) @ transform.T)


def kernel_weights(time_us, mu_khz):
    """-> (mu, time) AGP kernel weights at cyclic cutoffs in kHz (``agp_kernel_weights``)."""
    return np.array([agp_kernel_weights(time_us, cutoff / 1000) for cutoff in np.atleast_1d(mu_khz)])


def kernel_stage(time_us, correlation, draws=None, mu_khz=(), scale=1.):
    """-> (values, errors), mu last: ``scale`` times the kernel integral of C at each cutoff.

    ``scale`` sets the convention: (2 pi / 1000)^2 gives kHz^-2 for a parameter in cyclic kHz
    (``agp_metric``); times (1000 g)^2 gives g^2 ||A_mu||^2 (``agp``).
    """
    weights = scale * kernel_weights(time_us, mu_khz)
    values = np.asarray(correlation, dtype=float) @ weights.T
    if draws is None or len(draws) == 0:
        return values, np.full(values.shape, np.nan)
    return values, draw_error(np.asarray(draws, dtype=float) @ weights.T)
