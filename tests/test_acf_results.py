import numpy as np
import pytest

from isttc.acfunc import (
    TrialACFResult,
    acf_pearsonr_trial_avg,
    acf_sttc,
    acf_sttc_fast,
    acf_sttc_trial_avg,
    acf_sttc_trial_concat,
)


@pytest.fixture
def trials():
    return [np.array([1, 11, 21]), np.array([2, 12, 24]), np.array([3, 13, 28])]


def test_trial_averages_support_named_access_and_unpacking(trials):
    counts = np.array([[0, 0, 2], [1, 1, 1], [2, 2, 0]])
    pearson = acf_pearsonr_trial_avg(counts, n_lags=3)
    sttc = acf_sttc_trial_avg(
        trials, n_lags=3, bin_width=10, sttc_dt=1, trial_spacing=50, verbose=False
    )

    for result in (pearson, sttc):
        assert isinstance(result, TrialACFResult)
        matrix, average = result
        assert matrix is result.matrix
        assert average is result.average
        assert matrix.shape == (3, 3)
        assert average.shape == (3,)
        assert matrix.dtype == average.dtype == np.float64
        np.testing.assert_allclose(average, [np.diag(matrix, k).mean() for k in range(3)])

    np.testing.assert_allclose(pearson.average, [1, 0, -1], atol=1e-14)
    np.testing.assert_allclose(sttc.average, [1, 4 / 7, 1 / 7])


@pytest.mark.parametrize(("estimator", "dtype"), [(acf_sttc, np.float64), (acf_sttc_fast, np.float32)])
def test_continuous_acf_returns_one_dimensional_array(estimator, dtype, trials):
    values = estimator(trials[0], n_lags=2, lag_shift=10, sttc_dt=1, duration=30)

    assert isinstance(values, np.ndarray)
    assert values.dtype == dtype
    np.testing.assert_allclose(values, [1, 1, 1])


def test_concatenated_acf_returns_one_dimensional_array(trials):
    values = acf_sttc_trial_concat(
        trials,
        n_lags=2,
        lag_shift=10,
        sttc_dt=1,
        trial_duration=30,
        trial_spacing=50,
        verbose=False,
    )

    assert isinstance(values, np.ndarray)
    assert values.dtype == np.float64
    np.testing.assert_allclose(values, [1, 7 / 13, 1 / 7])
