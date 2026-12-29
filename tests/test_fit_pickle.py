import pickle

import numpy as np
import pytest

from isttc.tau import fit_multi_exponential, fit_single_exp, func_multi_exp


def _assert_restored_array(restored, original):
    np.testing.assert_array_equal(restored, original)
    assert not restored.flags.writeable
    with pytest.raises(ValueError):
        restored.flat[0] = 123


@pytest.mark.parametrize("protocol", [4, 5])
def test_single_fit_pickle_round_trip(protocol):
    fit = fit_single_exp(np.exp(-np.arange(30) / 5.0))
    restored = pickle.loads(pickle.dumps(fit, protocol=protocol))

    assert restored.success
    assert restored.parameters == fit.parameters
    assert restored.tau_ci == fit.tau_ci
    _assert_restored_array(restored.covariance, fit.covariance)


@pytest.mark.parametrize("protocol", [4, 5])
def test_multi_fit_pickle_round_trip(protocol):
    lags = np.arange(60, dtype=float)
    acf = func_multi_exp(lags, 0.6, 3.0, 0.2, 15.0, 0.1)
    fit = fit_multi_exponential(acf, max_components=2)
    restored = pickle.loads(pickle.dumps(fit, protocol=protocol))

    assert restored.config == fit.config
    assert restored.selected is restored.candidates[fit.n_components - 1]
    np.testing.assert_array_equal(restored.predict(), fit.predict())
    _assert_restored_array(restored.data.lag_times, fit.data.lag_times)
    _assert_restored_array(restored.data.acf, fit.data.acf)
    for candidate, original in zip(restored.candidates, fit.candidates):
        assert candidate.parameters == original.parameters
        _assert_restored_array(candidate.covariance, original.covariance)


@pytest.mark.parametrize("protocol", [4, 5])
def test_pickle_round_trip_without_stored_data_or_covariance(protocol):
    # Three observations are insufficient for even the one-component model.
    fit = fit_multi_exponential(np.arange(4.0), max_components=1, store_data=False)
    restored = pickle.loads(pickle.dumps(fit, protocol=protocol))

    assert restored.data is None
    assert restored.selected is None
    assert restored.candidates[0].covariance is None
    assert restored.candidates[0].status is fit.candidates[0].status
