"""Known-truth tests of the AGP stage estimators (fitting/qsim/agp_stages.py)."""
import numpy as np

from fitting.qsim.agp import agp_kernel_weights, cosine_transform_weights, fit_exponential_background
from fitting.qsim.agp_stages import (background_fit, background_stage, draw_error, kernel_stage,
                                     spectrum_stage)

TIME_US = np.linspace(0, 60, 151)
AMPLITUDE, RATE = 0.8, 0.05


def truth():
    """A decaying DC part and a fast transient that is gone after 10 us."""
    return AMPLITUDE * np.exp(-RATE * TIME_US) + 0.5 * np.cos(2 * np.pi * 0.2 * TIME_US) * np.exp(-TIME_US)


def noisy_draws(sigma, count=400, seed=3):
    rng = np.random.default_rng(seed)
    return truth() + sigma * rng.standard_normal((count, len(TIME_US)))


def test_background_fit_recovers_the_decay_and_its_connected_part():
    result = background_fit(TIME_US, np.stack([truth(), -truth()]), start_us=15)
    assert result["valid"].all()
    np.testing.assert_allclose(result["amplitude"], [AMPLITUDE, -AMPLITUDE], rtol=1e-6)
    np.testing.assert_allclose(result["rate_per_us"], RATE, rtol=1e-6)
    transient = 0.5 * np.cos(2 * np.pi * 0.2 * TIME_US) * np.exp(-TIME_US)
    np.testing.assert_allclose(result["connected"][0], transient, atol=1e-6)


def test_a_growing_trace_is_not_a_valid_background():
    result = background_fit(TIME_US, np.exp(0.05 * TIME_US), start_us=15)
    assert not result["valid"]
    assert np.isnan(result["connected"]).all()


def test_a_background_that_decays_before_the_fit_window_is_not_valid():
    """Its amplitude is an extrapolation; a noisy draw of such a fit once gave A ~ 1e75."""
    slow, fast = np.exp(-0.1 * TIME_US), 1e6 * np.exp(-1.0 * TIME_US)  # rate * start: 1.5, 15
    result = background_fit(TIME_US, np.stack([slow, fast]), start_us=15)
    np.testing.assert_array_equal(result["valid"], [True, False])
    assert np.isfinite(result["connected"][0]).all() and np.isnan(result["connected"][1]).all()


def test_background_errors_come_from_a_new_fit_of_each_draw():
    sigma = 0.01
    draws = noisy_draws(sigma)
    result = background_stage(TIME_US, truth(), draws, start_us=15)
    # The covariance of one weighted fit predicts the spread of the refits.
    fit = fit_exponential_background(TIME_US, truth(), np.full(len(TIME_US), sigma), 15)
    np.testing.assert_allclose(result["amplitude_err"], np.sqrt(fit["covariance"][0, 0]), rtol=0.15)
    np.testing.assert_allclose(result["rate_per_us_err"], np.sqrt(fit["covariance"][1, 1]), rtol=0.15)
    assert result["valid_fraction"] == 1
    assert result["connected_draws"].shape == draws.shape


def test_linear_stage_errors_match_independent_point_noise():
    sigma = 0.02
    draws = noisy_draws(sigma, count=2000)
    weights = agp_kernel_weights(TIME_US, 0.01)
    values, errors = kernel_stage(TIME_US, truth(), draws, mu_khz=[10.])
    np.testing.assert_allclose(values, [weights @ truth()])
    np.testing.assert_allclose(errors, [sigma * np.linalg.norm(weights)], rtol=0.06)
    frequencies = np.array([0., 50., 200.])
    spectrum, spectrum_errors = spectrum_stage(TIME_US, truth(), draws, frequencies)
    transform = cosine_transform_weights(TIME_US, frequencies / 1000) / 1000
    np.testing.assert_allclose(spectrum, transform @ truth())
    np.testing.assert_allclose(spectrum_errors, sigma * np.linalg.norm(transform, axis=1), rtol=0.06)


def test_without_draws_the_errors_are_nan_not_zero():
    _, errors = kernel_stage(TIME_US, truth(), None, mu_khz=[10.])
    assert np.isnan(errors).all()
    assert np.isnan(draw_error(np.ones((1, 3)))).all()
    assert np.isnan(background_stage(TIME_US, truth(), None, 15)["connected_err"]).all()
