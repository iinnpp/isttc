import logging

import numpy as np

from isttc import acfunc, spike_utils, tau


def test_trial_acfs_and_failed_fits_are_quiet_by_default(capsys, caplog):
    trials = [np.array([1, 11, 21]), np.array([2, 12, 24])]
    acfunc.acf_sttc_trial_avg(trials, n_lags=3, bin_width=10, sttc_dt=1, trial_spacing=50)
    acfunc.acf_sttc_trial_concat(
        trials, n_lags=2, lag_shift=10, sttc_dt=1, trial_duration=30, trial_spacing=50
    )
    pearson = acfunc.acf_pearsonr_trial_avg(np.zeros((4, 3)), n_lags=3)
    fit = tau.fit_single_exp(np.full(10, np.nan))

    assert np.isnan(pearson.average[1:]).all()
    assert not fit.success
    assert capsys.readouterr() == ("", "")
    assert not any(r.name.startswith("isttc.") and r.levelno >= logging.WARNING for r in caplog.records)


def test_package_debug_logging_summarizes_undefined_correlations(caplog):
    counts = np.zeros((40, 20))
    with caplog.at_level(logging.DEBUG, logger="isttc"):
        result = acfunc.acf_pearsonr_trial_avg(counts, n_lags=20)

    assert np.isnan(result.average[1:]).all()
    records = [r for r in caplog.records if r.name.startswith("isttc.")]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG
    assert "190 pairs with constant input" in records[0].getMessage()
    assert "19 undefined lags" in records[0].getMessage()


def test_debug_logging_preserves_results_and_failure_details(caplog):
    with caplog.at_level(logging.DEBUG, logger="isttc"):
        counts = spike_utils.bin_spike_train([10, 25, 70], bin_width=50, duration=100)
        fit = tau.fit_single_exp(np.full(10, np.nan))

    np.testing.assert_array_equal(counts, [2, 1])
    assert fit.message == "ValueError"
    assert "Binned 3 spikes" in caplog.text
    assert "Single-exponential fit failed with ValueError" in caplog.text
