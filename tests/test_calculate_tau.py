import numpy as np
from scipy import stats

from isttc._core import fitting
from isttc.acfunc import acf_sttc_fast
from isttc.spike_utils import simulate_hawkes_thinning
from isttc.tau import CandidateStatus, fit_multi_exponential, fit_single_exp, func_multi_exp


def test_fit_single_exp_ci_uses_only_fitted_observations(monkeypatch):
    ydata = np.linspace(1.0, 0.1, 11)
    popt = np.array([1.0, 2.0, 0.0])
    pcov = np.eye(3)

    def fake_curve_fit(*args, **kwargs):
        return popt, pcov

    monkeypatch.setattr(fitting, "curve_fit", fake_curve_fit)
    fit = fit_single_exp(ydata, start_index=1)

    assert fit.n_observations == 10
    expected_margin = stats.t.ppf(0.975, df=10 - 3)
    np.testing.assert_allclose(
        [fit.tau_ci.lower, fit.tau_ci.upper], [2 - expected_margin, 2 + expected_margin]
    )


def test_func_multi_exp_sums_all_components():
    x = np.array([0.0, 10.0, 20.0])
    actual = func_multi_exp(x, 0.7, 10.0, 0.3, 100.0, 0.05)
    expected = 0.7 * np.exp(-x / 10.0) + 0.3 * np.exp(-x / 100.0) + 0.05

    np.testing.assert_allclose(actual, expected)


def test_one_component_multi_exp_is_nested_with_single_exp():
    lag_steps = np.arange(101, dtype=float)
    acf = 0.4 * (np.exp(-lag_steps / 12.0) + 0.075)

    single_fit = fit_single_exp(acf, start_index=1)
    multi_fit = fit_multi_exponential(acf, lag_times=lag_steps, start_index=1, max_components=1)

    parameters = single_fit.parameters
    np.testing.assert_allclose(multi_fit.amplitudes, [parameters.amplitude], rtol=1e-6)
    np.testing.assert_allclose(multi_fit.taus, [single_fit.tau], rtol=1e-6)
    np.testing.assert_allclose(
        multi_fit.baseline,
        parameters.amplitude * parameters.offset,
        rtol=1e-6,
    )
    assert multi_fit.candidates[0].n_parameters == 3


def test_fit_multi_exponential_selects_two_components_and_returns_all_taus():
    lag_times = np.arange(0.0, 505.0, 5.0)
    rng = np.random.default_rng(42)
    acf = (
        0.7 * np.exp(-lag_times / 25.0)
        + 0.3 * np.exp(-lag_times / 180.0)
        + 0.04
        + rng.normal(0.0, 0.001, lag_times.size)
    )

    fit = fit_multi_exponential(acf, lag_times=lag_times, max_components=3)

    assert fit.success
    assert fit.n_components == 2
    assert fit.taus.shape == (2,)
    assert np.all(np.diff(fit.taus) > 0)
    np.testing.assert_allclose(fit.taus, [25.0, 180.0], rtol=0.15)
    np.testing.assert_allclose(fit.baseline, 0.04, atol=0.005)
    assert len(fit.candidates) == 3


def test_multi_exp_baseline_prevents_upper_bound_timescale_artifact():
    lag_times = np.arange(0.0, 1001.0, 10.0)
    acf = 0.3 * np.exp(-lag_times / 100.0) + 0.03
    fits = [
        fit_multi_exponential(acf, lag_times=lag_times, max_components=2, max_tau=max_tau)
        for max_tau in (500.0, 1000.0, 5000.0)
    ]

    assert all(fit.n_components == 1 for fit in fits)
    np.testing.assert_allclose([fit.tau_eff for fit in fits], 100.0, rtol=1e-6)
    np.testing.assert_allclose([fit.baseline for fit in fits], 0.03, rtol=1e-6)


def test_fit_multi_exponential_does_not_reject_low_r_squared():
    lag_times = np.arange(0.0, 105.0, 5.0)
    acf = np.array([
        1.0, 0.3, 0.8, 0.2, 0.7, 0.1, 0.6, 0.0, 0.5, -0.1, 0.4,
        -0.2, 0.3, -0.3, 0.2, -0.4, 0.1, -0.5, 0.0, -0.6, -0.1,
    ])

    fit = fit_multi_exponential(acf, lag_times=lag_times, max_components=1)

    assert fit.success
    assert fit.n_components == 1
    assert fit.r_squared < 0.5


def test_fit_multi_exponential_rejects_component_below_one_percent():
    lag_times = np.arange(0.0, 505.0, 5.0)
    acf = (
        0.995 * np.exp(-lag_times / 50.0)
        + 0.005 * np.exp(-lag_times / 250.0)
        + 0.02
    )

    fit = fit_multi_exponential(acf, lag_times=lag_times, max_components=2, min_component_fraction=0.01)
    one_component, two_component = fit.candidates

    # BIC alone prefers the exact two-component fit, but its 0.5% component
    # is below the minimum contribution and therefore makes it ineligible.
    assert two_component.bic < one_component.bic
    assert np.min(two_component.component_fractions) < 0.01
    assert not two_component.eligible
    assert fit.n_components == 1
    assert fit.selected is one_component
    assert one_component.eligible
    assert two_component.success
    assert two_component.status is CandidateStatus.BELOW_MIN_FRACTION
    np.testing.assert_allclose(two_component.predict(lag_times), acf, atol=1e-8)


def _recover_hawkes_timescale(target_tau_ms, seed):
    duration_ms = 600_000
    lag_shift_ms = 10.0
    n_lags = 100
    spikes = simulate_hawkes_thinning(
        firing_rate_hz=5.0,
        tau_ms=target_tau_ms,
        alpha=0.5,
        duration_ms=duration_ms,
        seed=seed,
    )
    acf = acf_sttc_fast(
        spikes,
        n_lags=n_lags,
        lag_shift=lag_shift_ms,
        sttc_dt=5.0,
        duration=duration_ms,
    )

    single_fit = fit_single_exp(acf, start_index=1)
    single_tau_ms = single_fit.tau * lag_shift_ms

    lag_times_ms = np.arange(n_lags + 1) * lag_shift_ms
    multi_fit = fit_multi_exponential(acf, lag_times=lag_times_ms, start_index=1)

    assert single_fit.success
    assert multi_fit.success
    return single_tau_ms, multi_fit.tau_eff, multi_fit.n_components


def test_multi_exponential_recovers_hawkes_timescales_across_replicates():
    settings = [
        (target_tau_ms, 100 + replicate + int(target_tau_ms))
        for target_tau_ms in (50.0, 100.0, 200.0)
        for replicate in range(4)
    ]
    single_errors = []
    multi_errors = []
    selected_components = []

    for target_tau_ms, seed in settings:
        single_tau_ms, multi_tau_ms, n_components = _recover_hawkes_timescale(
            target_tau_ms, seed
        )
        single_errors.append(abs(single_tau_ms - target_tau_ms) / target_tau_ms)
        multi_errors.append(abs(multi_tau_ms - target_tau_ms) / target_tau_ms)
        selected_components.append(n_components)

    single_errors = np.asarray(single_errors)
    multi_errors = np.asarray(multi_errors)
    diagnostics = (
        f"single errors={single_errors.tolist()}, "
        f"multi errors={multi_errors.tolist()}, "
        f"selected components={selected_components}"
    )

    # Both methods should recover each generating timescale reasonably well.
    assert np.max(single_errors) < 0.25, diagnostics
    assert np.max(multi_errors) < 0.25, diagnostics

    # A selected one-component model is equivalent to fit_single_exp, apart
    # from numerical optimization details. Additional components may improve
    # recovery, but should not materially degrade it across these replicates.
    one_component = np.asarray(selected_components) == 1
    np.testing.assert_allclose(
        multi_errors[one_component],
        single_errors[one_component],
        atol=1e-5,
    )
    assert np.mean(multi_errors) < np.mean(single_errors), diagnostics
    assert np.median(multi_errors) < np.median(single_errors), diagnostics
    assert np.max(multi_errors - single_errors) < 0.01, diagnostics
    assert np.count_nonzero(multi_errors < single_errors - 0.01) >= 2, diagnostics
