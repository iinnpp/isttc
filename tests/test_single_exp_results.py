from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from scipy import stats

from isttc._core import fitting
from isttc.tau import (
    ConfidenceInterval,
    FitStatus,
    SingleExpFitResult,
    SingleExpParameters,
    fit_single_exp,
    fit_single_exp_2d,
    func_single_exp,
)


def test_single_fit_exposes_parameters_and_diagnostics():
    x = np.arange(60)
    acf = func_single_exp(x, 0.4, 10.0, 0.075)
    fit = fit_single_exp(acf)

    assert isinstance(fit, SingleExpFitResult)
    assert isinstance(fit.parameters, SingleExpParameters)
    assert isinstance(fit.tau_ci, ConfidenceInterval)
    assert fit.status is FitStatus.SUCCESS
    assert fit.success
    assert fit.message == ""
    assert fit.tau == fit.parameters.tau
    assert fit.tau_ci.method == "student_t"
    assert fit.tau_ci.level == 0.95
    assert fit.r_squared == pytest.approx(1.0)
    assert fit.explained_variance == pytest.approx(1.0)
    np.testing.assert_allclose(fit.parameters, [0.4, 10.0, 0.075], rtol=1e-6)
    np.testing.assert_allclose(func_single_exp(x, *fit.parameters), acf, rtol=1e-6)


def test_stacked_fit_counts_all_included_lags_and_uses_normal_interval():
    x = np.arange(20)
    acf = func_single_exp(x, 0.8, 4.0, 0.1)
    acfs = np.vstack([acf, acf + 0.01, acf - 0.01])
    fit = fit_single_exp_2d(acfs, start_index=2)

    assert isinstance(fit, SingleExpFitResult)
    assert fit.success
    assert fit.n_observations == 3 * 18
    assert fit.tau == pytest.approx(4.0)
    assert fit.tau_ci.method == "normal"
    assert fit.tau_ci.level == 0.95
    margin = stats.norm.ppf(0.975) * np.sqrt(fit.covariance[1, 1])
    assert fit.tau_ci.lower == pytest.approx(fit.tau - margin)
    assert fit.tau_ci.upper == pytest.approx(fit.tau + margin)


def test_custom_model_retains_its_own_offset_parameter():
    def additive(x, amplitude, tau, offset):
        return amplitude * np.exp(-x / tau) + offset

    x = np.arange(60)
    fit = fit_single_exp(additive(x, 0.4, 10.0, 0.03), model=additive)
    assert fit.parameters.offset == pytest.approx(0.03)


@pytest.mark.parametrize("estimator", [fit_single_exp, fit_single_exp_2d])
def test_irregular_lags_preserve_the_time_origin_and_exclude_leading_values(estimator):
    lags = np.array([0.25, 0.5, 1.0, 1.25, 2.0, 3.5, 5.0, 7.5, 12.0])
    acf = func_single_exp(lags, 0.6, 2.0, 0.05)
    acf[:2] = np.nan
    values = acf if estimator is fit_single_exp else np.stack([acf, acf + 0.01, acf - 0.01])

    fit = estimator(values, lag_times=lags.tolist(), start_index=2)

    assert fit.success
    assert fit.n_observations == values[..., 2:].size
    np.testing.assert_allclose(fit.parameters, [0.6, 2.0, 0.05], rtol=1e-6)


@pytest.mark.parametrize("estimator", [fit_single_exp, fit_single_exp_2d])
def test_single_exp_recovers_200_ms_decay_at_50_ms_spacing(estimator):
    # Regression for #7: a starting tau of 1 ms gave a flat curve at every fitted lag.
    lags_ms = np.arange(20) * 50.0
    acf = 0.4 * np.exp(-lags_ms / 200.0) + 0.03
    acf[0] = 1.0
    values = acf if estimator is fit_single_exp else np.stack([acf, acf - 0.005, acf + 0.005])

    fit = estimator(values, lag_times=lags_ms)
    steps = estimator(values)

    assert fit.success and steps.success
    assert fit.tau == pytest.approx(200.0)
    assert steps.tau == pytest.approx(4.0)
    assert fit.r_squared > 0.99


def test_stacked_initial_tau_uses_full_lag_axis_before_slicing_and_repetition(monkeypatch):
    lags = np.array([0, 100, 110, 130, 160, 200])
    acf = func_single_exp(lags, 0.4, 120.0, 0.075)

    def fake_curve_fit(model, x, y, *, p0, **kwargs):
        # The median of [100, 10, 20, 30, 40] is 30.
        assert p0 == (1.0, 30.0, 1.0)
        return np.array([0.4, 120.0, 0.075]), np.eye(3)

    monkeypatch.setattr(fitting, "curve_fit", fake_curve_fit)
    fit = fit_single_exp_2d(np.stack([acf, acf]), lag_times=lags, start_index=1)
    assert fit.success


@pytest.mark.parametrize("estimator", [fit_single_exp, fit_single_exp_2d])
@pytest.mark.parametrize(
    "lags_ms",
    [
        pytest.param(np.arange(20) * 50, id="regular"),
        pytest.param([0, 50, 75, 100, 125, 200, 250, 325, 350, 500, 600, 800, 950], id="irregular"),
    ],
)
def test_single_exp_diagnostics_scale_with_lag_units(estimator, lags_ms):
    lags_s = np.asarray(lags_ms) / 1000
    acf = 0.4 * np.exp(-lags_s / 0.2) + 0.03
    values = acf if estimator is fit_single_exp else np.stack([acf, acf - 0.005, acf + 0.005])
    # Noise gives nonzero uncertainty even when fitting a single curve.
    values = values + np.random.default_rng(42).normal(0, 0.002, values.shape)
    seconds = estimator(values, lag_times=lags_s)
    assert seconds.success

    for scale in (1000, 30_000):  # milliseconds and samples at 30 kHz
        fit = estimator(values, lag_times=lags_s * scale)
        assert fit.success
        assert fit.tau / scale == pytest.approx(seconds.tau, rel=1e-5)
        assert fit.tau_ci.lower / scale == pytest.approx(seconds.tau_ci.lower, rel=1e-5)
        assert fit.tau_ci.upper / scale == pytest.approx(seconds.tau_ci.upper, rel=1e-5)
        assert fit.r_squared == pytest.approx(seconds.r_squared)
        assert fit.explained_variance == pytest.approx(seconds.explained_variance)
        # Tau's variance scales quadratically and its cross-covariances linearly.
        units = np.array([1.0, scale, 1.0])
        np.testing.assert_allclose(
            fit.covariance / np.outer(units, units), seconds.covariance, rtol=1e-4
        )


@pytest.mark.parametrize("estimator", [fit_single_exp, fit_single_exp_2d])
@pytest.mark.parametrize(
    "lags",
    [
        [0, 1, 2],
        [[0, 1, 2, 3]],
        [-1, 0, 1, 2],
        [0, 1, 1, 3],
        [0, 2, 1, 3],
        [0, 1, np.nan, 3],
        [0, 1, 2, np.inf],
    ],
)
def test_invalid_lag_axis_is_rejected_before_fitting(estimator, lags):
    values = np.ones(4) if estimator is fit_single_exp else np.ones((2, 4))
    with pytest.raises(ValueError, match="lag_times"):
        estimator(values, lag_times=lags)


@pytest.mark.parametrize("estimator", [fit_single_exp, fit_single_exp_2d])
@pytest.mark.parametrize("start_index", [-1, 4])
def test_start_index_must_select_an_existing_lag(estimator, start_index):
    values = np.ones(4) if estimator is fit_single_exp else np.ones((2, 4))
    with pytest.raises(ValueError, match="start_index"):
        estimator(values, start_index=start_index)


@pytest.mark.parametrize(
    ("estimator", "shape", "count", "method"),
    [(fit_single_exp, (10,), 9, "student_t"), (fit_single_exp_2d, (2, 10), 18, "normal")],
)
def test_failed_fit_preserves_shape_and_metadata(estimator, shape, count, method):
    fit = estimator(np.full(shape, np.nan))

    assert fit.status is FitStatus.FAILED
    assert not fit.success
    assert fit.message
    assert fit.n_observations == count
    assert fit.tau_ci.level == 0.95
    assert fit.tau_ci.method == method
    assert np.isnan([fit.tau, fit.tau_ci.lower, fit.tau_ci.upper]).all()
    assert np.isnan([fit.r_squared, fit.explained_variance]).all()
    assert np.isnan(fit.parameters).all()
    assert fit.covariance.shape == (3, 3)
    assert np.isnan(fit.covariance).all()


def test_fit_protects_parameters_interval_and_covariance():
    source = np.eye(3)
    fit = replace(fit_single_exp(np.exp(-np.arange(12) / 3.0)), covariance=source)
    source[0, 0] = 2.0
    assert fit.covariance[0, 0] == 1.0

    with pytest.raises(FrozenInstanceError):
        fit.r_squared = 0.5
    with pytest.raises(AttributeError):
        fit.parameters.tau = 123
    with pytest.raises(FrozenInstanceError):
        fit.tau_ci.upper = 123
    with pytest.raises(ValueError):
        fit.covariance[0, 0] = 123
