"""theory.qsim.agp: spectral weights, the closed-system correlation and the spectral AGP."""
import numpy as np

from theory.qsim.agp import probe_values, spectral_agp, spectral_weights, two_time_correlation
from theory.qsim.central_boson import fixed_n_hamiltonian


def test_weights_give_c0_and_a_real_even_correlation():
    model = fixed_n_hamiltonian(3, 5, [.03, -.01, .02, -.04], [.02] * 4, -.027)
    for mode, probe in [(4, "number"), (4, "number_squared"), (0, "kerr")]:
        values = probe_values(model.fock_basis, mode, probe)
        differences, weights = spectral_weights(model, values)
        np.testing.assert_allclose(weights.sum(), np.mean(values**2))
        times = np.array([-3., 0., 3.])
        correlation = two_time_correlation(differences, weights, times)
        np.testing.assert_allclose(correlation[1], np.mean(values**2))
        np.testing.assert_allclose(correlation[0], correlation[2])


def test_spectral_agp_is_a_lorentzian_filter_and_keeps_scalars():
    differences = np.array([[0., .01], [-.01, 0.]])
    weights = np.array([[.5, .25], [.25, .5]])
    cutoff, coupling = .004, .02
    expected = coupling**2 * 2 * .25 * .01**2 / (.01**2 + cutoff**2)**2
    assert isinstance(spectral_agp(differences, weights, cutoff, coupling), float)
    np.testing.assert_allclose(spectral_agp(differences, weights, cutoff, coupling), expected)
    np.testing.assert_allclose(spectral_agp(differences, weights, [cutoff, cutoff], coupling),
                               [expected] * 2)


def test_damped_agp_is_the_infinite_kernel_integral_of_the_damped_correlation():
    from fitting.qsim.agp import finite_time_agp
    from theory.qsim.agp import damped_agp, damped_correlation, split_dc

    model = fixed_n_hamiltonian(2, 3, [.03, -.01], [.02] * 2, -.027)
    differences, weights = spectral_weights(model, probe_values(model.fock_basis, 2))
    dc, mask = split_dc(differences, weights)
    np.testing.assert_allclose(dc, weights[mask].sum())
    assert 0 < dc < weights.sum()
    np.testing.assert_allclose(damped_agp(differences, weights, .005, .02),
                               spectral_agp(differences, weights, .005, .02))
    rates = np.where(mask, 1 / 300., 1 / 150.)  # DC and oscillating parts decay differently
    times = np.linspace(0, 6000, 600001)
    window = finite_time_agp(times, damped_correlation(differences, weights, times, rates), .005)
    np.testing.assert_allclose(damped_agp(differences, weights, [.005], .02, rates),
                               [(2 * np.pi * .02)**2 * window["values"]], rtol=1e-6)
    # A decaying constant is not removed: it adds w rate / (2 mu (mu + rate)^2).
    mu, rate = 2 * np.pi * .005, 1 / 300.
    np.testing.assert_allclose(damped_agp([[0.]], [[1.]], .005, .02, rate),
                               (2 * np.pi * .02)**2 * rate / (2 * mu * (mu + rate)**2))


def test_window_agp_is_the_exact_finite_window_integral():
    from fitting.qsim.agp import agp_kernel_weights
    from theory.qsim.agp import damped_agp, damped_correlation, window_agp

    model = fixed_n_hamiltonian(2, 3, [.03, -.01], [.02] * 2, -.027)
    differences, weights = spectral_weights(model, probe_values(model.fock_basis, 2))
    rates = 1 / 250.
    times = np.linspace(0, 120, 120001)  # dense grid: the piecewise-linear rule is then exact enough
    grid = (2 * np.pi * .02)**2 * agp_kernel_weights(times, .008) @ damped_correlation(
        differences, weights, times, rates)
    np.testing.assert_allclose(window_agp(differences, weights, .008, .02, 120., rates), grid, rtol=1e-7)
    assert isinstance(window_agp(differences, weights, .008, .02, 120.), float)
    np.testing.assert_allclose(window_agp(differences, weights, [.008], .02, 1e5, rates),
                               [damped_agp(differences, weights, .008, .02, rates)])
    # A constant over [0, T]: T e^{-mu T} / (2 mu) per unit weight.
    mu = 2 * np.pi * .008
    np.testing.assert_allclose(window_agp([[0.]], [[1.]], .008, .02, 50.),
                               (2 * np.pi * .02)**2 * 50 * np.exp(-mu * 50) / (2 * mu))


def test_ensemble_dc_is_the_long_time_average_of_c1():
    from theory.qsim.agp_ensemble import ensemble_dc, ensemble_metric_prediction

    rng = np.random.default_rng(3)
    detunings = rng.normal(0, .03, (3, 2))
    couplings, kerr, directions, swap = [.02, .025], -.01, [0, 4, 7], [4, 7]
    dc = ensemble_dc(2, detunings, couplings, kerr, directions, swap)
    times = np.concatenate([[0.], np.sort(rng.uniform(0, 1e7, 40000))])
    trace = ensemble_metric_prediction(2, detunings, couplings, kerr, directions, swap,
                                       np.ones((3, 2)), times, [10.])["C1_theory"]
    np.testing.assert_allclose(trace[:, 1:].mean(axis=1), dc, atol=3e-3)
    assert (dc < trace[:, 0]).all()
    # With no couplings every probe is conserved: C1 is all DC.
    still = ensemble_dc(2, detunings, [0., 0.], kerr, directions, swap)
    static = ensemble_metric_prediction(2, detunings, [0., 0.], kerr, directions, swap,
                                        np.ones((3, 2)), [0., 50.], [10.])["C1_theory"]
    np.testing.assert_allclose(still, static[:, 0], atol=1e-12)
