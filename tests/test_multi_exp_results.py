from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from isttc._core import fitting
from isttc.tau import (
    CandidateStatus,
    ExpComponent,
    ExpFitCandidate,
    FitData,
    FitStatus,
    MultiExpFitConfig,
    MultiExpFitResult,
    MultiExpParameters,
    fit_multi_exponential,
    func_multi_exp,
)


def test_selected_model_keeps_component_pairs_and_covariance_in_tau_order(monkeypatch):
    lags = np.arange(21, dtype=float)
    acf = func_multi_exp(lags, 0.6, 3.0, 0.2, 15.0, 0.1)
    covariance = np.arange(25, dtype=float).reshape(5, 5)
    covariance = covariance @ covariance.T

    def fake_curve_fit(model, x, y, *, p0, **kwargs):
        if len(p0) == 3:
            return np.array([0.8, 6.0, 0.1]), np.eye(3)
        # Return the slow component first and the baseline last.
        return np.array([0.2, 15.0, 0.6, 3.0, 0.1]), covariance

    monkeypatch.setattr(fitting, "curve_fit", fake_curve_fit)
    fit = fit_multi_exponential(acf, max_components=2, n_initializations=1)

    assert isinstance(fit, MultiExpFitResult)
    assert fit.status is FitStatus.SUCCESS
    assert fit.success and not fit.message
    assert isinstance(fit.candidates, tuple)
    first, second = fit.candidates
    assert isinstance(second, ExpFitCandidate)
    assert first.eligible and second.eligible
    assert second.status is CandidateStatus.ELIGIBLE
    assert fit.selected is second
    assert fit.bic == second.bic < first.bic
    assert fit.rss == second.rss == pytest.approx(0.0)
    assert fit.r_squared == second.r_squared == pytest.approx(1.0)
    assert fit.explained_variance == second.explained_variance == pytest.approx(1.0)
    assert fit.parameters is second.parameters
    assert fit.parameters == MultiExpParameters(
        components=(ExpComponent(0.6, 3.0), ExpComponent(0.2, 15.0)), baseline=0.1
    )
    assert fit.n_components == fit.parameters.n_components == 2
    assert second.n_parameters == len(fit.parameters.as_tuple()) == 5
    assert fit.parameters.as_tuple() == (0.6, 3.0, 0.2, 15.0, 0.1)
    assert fit.covariance is second.covariance
    order = [2, 3, 0, 1, 4]
    np.testing.assert_array_equal(fit.covariance, covariance[np.ix_(order, order)])
    np.testing.assert_array_equal(fit.amplitudes, [0.6, 0.2])
    np.testing.assert_array_equal(fit.taus, [3.0, 15.0])
    np.testing.assert_allclose(fit.component_fractions, [0.75, 0.25])
    assert fit.tau_eff == pytest.approx(6.0)
    assert fit.baseline == 0.1


def test_candidate_retains_best_attempt_across_initializations(monkeypatch):
    lags = np.arange(21, dtype=float)
    acf = func_multi_exp(lags, 0.6, 3.0, 0.1)
    attempts = iter([8.0, 3.0, 4.0])

    def fake_curve_fit(*args, **kwargs):
        tau = next(attempts)
        return np.array([0.6, tau, 0.1]), np.eye(3) * tau

    monkeypatch.setattr(fitting, "curve_fit", fake_curve_fit)
    fit = fit_multi_exponential(acf, max_components=1, n_initializations=3)

    assert len(fit.candidates) == 1
    assert fit.tau_eff == pytest.approx(3.0)
    assert fit.rss == pytest.approx(0.0)
    np.testing.assert_array_equal(fit.covariance, np.eye(3) * 3.0)


def test_stored_data_and_predictions_use_only_fitted_observations():
    lags = np.arange(0.0, 30.0, 2.0)
    acf = 0.7 * np.exp(-lags / 6.0) + 0.04
    lags[4] = np.inf
    acf[[6, -1]] = np.nan
    fit = fit_multi_exponential(
        acf, lag_times=lags, start_index=2, max_components=1,
        min_component_fraction=0.03, n_initializations=2,
    )

    assert fit.config == MultiExpFitConfig(
        start_index=2, max_components=1, min_component_fraction=0.03,
        min_tau=2.0, max_tau=26.0, n_initializations=2,
    )
    assert isinstance(fit.data, FitData)
    kept = [2, 3, 5, 7, 8, 9, 10, 11, 12, 13]
    assert fit.n_observations == len(kept)
    np.testing.assert_array_equal(fit.data.lag_times, lags[kept])
    np.testing.assert_array_equal(fit.data.acf, acf[kept])
    predicted = fit.predict()
    np.testing.assert_allclose(predicted, acf[kept], atol=1e-7)
    np.testing.assert_array_equal(fit.residuals, acf[kept] - predicted)
    predicted[:] = 0
    np.testing.assert_allclose(fit.predict(), acf[kept], atol=1e-7)


def test_omitting_data_preserves_predictions_at_explicit_lags():
    lags = np.arange(31, dtype=float)
    acf = 0.3 * np.exp(-lags / 5.0) + 0.2
    fit = fit_multi_exponential(
        acf, max_components=1, min_tau=0.5, max_tau=50.0, store_data=False,
    )

    assert fit.data is None
    assert fit.n_observations == 30
    assert fit.config.min_tau == 0.5
    assert fit.config.max_tau == 50.0
    grid = np.linspace(0, 40, 100)
    np.testing.assert_allclose(fit.predict(grid), 0.3 * np.exp(-grid / 5.0) + 0.2)
    np.testing.assert_array_equal(fit.predict(grid), fit.selected.predict(grid))
    with pytest.raises(ValueError, match="lag_times"):
        fit.predict()
    with pytest.raises(RuntimeError, match="store_data=True"):
        _ = fit.residuals
    with pytest.raises(ValueError, match="one-dimensional"):
        fit.predict([[1, 2], [3, 4]])


def test_failed_and_skipped_candidates_remain_inspectable(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(fitting, "curve_fit", fail)
    fit = fit_multi_exponential(np.arange(6.0), max_components=2)

    assert fit.status is FitStatus.FAILED
    assert not fit.success
    assert fit.message == "no eligible model"
    assert fit.selected is fit.parameters is fit.covariance is None
    assert fit.n_components == 0
    assert fit.n_observations == fit.data.acf.size == 5
    assert fit.taus.size == fit.amplitudes.size == fit.component_fractions.size == 0
    assert np.isnan([
        fit.tau_eff, fit.baseline, fit.bic, fit.rss, fit.r_squared, fit.explained_variance
    ]).all()
    failed, skipped = fit.candidates
    assert failed.status is CandidateStatus.FIT_FAILED
    assert skipped.status is CandidateStatus.INSUFFICIENT_OBSERVATIONS
    for k, candidate in enumerate(fit.candidates, start=1):
        assert candidate.n_components == k
        assert candidate.n_parameters == 2 * k + 1
        assert not candidate.success and not candidate.eligible
        assert candidate.message
        assert candidate.parameters is candidate.covariance is None
        assert np.isnan(candidate.bic)
        with pytest.raises(RuntimeError, match="candidate"):
            candidate.predict([1.0, 2.0])
    with pytest.raises(RuntimeError, match="selected model"):
        fit.predict()
    with pytest.raises(RuntimeError, match="selected model"):
        _ = fit.residuals


def test_zero_total_amplitude_has_no_effective_timescale():
    params = MultiExpParameters((ExpComponent(0.0, 5.0), ExpComponent(0.0, 10.0)), 0.3)
    np.testing.assert_array_equal(params.component_fractions, [0.0, 0.0])
    assert np.isnan(params.tau_eff)
    np.testing.assert_allclose(params.predict([1, 2]), [0.3, 0.3])


def test_fit_protects_settings_components_observations_and_covariance():
    lags = np.arange(20, dtype=float)
    acf = np.exp(-lags / 4.0)
    fit = fit_multi_exponential(acf, max_components=1)
    data = FitData(lags, acf)
    matrix = np.eye(3)
    candidate = replace(fit.selected, covariance=matrix)
    lags[:] = acf[:] = matrix[:] = 0.0
    assert data.lag_times[1] == 1.0
    assert data.acf[0] == 1.0
    assert candidate.covariance[0, 0] == 1.0

    with pytest.raises(FrozenInstanceError):
        fit.selected = None
    with pytest.raises(FrozenInstanceError):
        fit.config.min_tau = 10.0
    with pytest.raises(FrozenInstanceError):
        fit.selected.status = CandidateStatus.FIT_FAILED
    with pytest.raises(FrozenInstanceError):
        fit.parameters.baseline = 0.0
    with pytest.raises(AttributeError):
        fit.parameters.components[0].tau = 100.0
    for array in (
        fit.data.lag_times, fit.data.acf, fit.covariance,
        fit.amplitudes, fit.taus, fit.component_fractions,
    ):
        assert array.dtype == np.float64
        with pytest.raises(ValueError):
            array.flat[0] = 123
