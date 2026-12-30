"""Scalar argument contracts shared by the public entry points."""

import numpy as np
import pytest

from isttc import acfunc, spike_utils, tau


@pytest.mark.parametrize("value", [2, np.int32(2), np.int64(2), np.uint64(2)])
def test_numpy_and_python_integer_counts(value):
    spikes = np.array([1, 3, 5])
    trials = spike_utils.get_trials(
        spikes, duration=np.uint64(6), trial_duration=np.int32(6), n_trials=value
    )
    assert len(trials) == 2
    np.testing.assert_array_equal(trials[0], spikes)


@pytest.mark.parametrize("count", [0, -1])
def test_trial_count_must_be_positive(count):
    with pytest.raises(ValueError, match="n_trials"):
        spike_utils.get_trials(np.array([]), duration=10, trial_duration=5, n_trials=count)


@pytest.mark.parametrize(
    "value", [True, np.bool_(False), 2.0, np.float32(2), 2.5, "2", 2j, np.array(2), np.timedelta64(2, "ms")]
)
def test_integer_arguments_do_not_coerce_other_types(value):
    with pytest.raises(TypeError, match="n_lags"):
        acfunc.acf_pearsonr_trial_avg(np.ones((3, 2)), n_lags=value)


@pytest.mark.parametrize("value", [False, np.bool_(True), "1", 1 + 0j, np.array(1.0), None])
def test_real_arguments_reject_non_numbers_and_booleans(value):
    with pytest.raises(TypeError, match="bin_width"):
        spike_utils.bin_spike_train([], bin_width=value, duration=10)


def test_binning_preserves_numpy_time_precision_and_names_trial_duration():
    counts = spike_utils.bin_spike_train([], bin_width=np.float32(0.1), duration=np.float32(0.5))
    assert counts.shape == (5,)
    with pytest.raises(ValueError, match="trial_duration"):
        spike_utils.bin_trials([[]], bin_width=1, trial_duration=np.nan)


@pytest.mark.parametrize("estimator", [acfunc.acf_sttc, acfunc.acf_sttc_fast])
@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("n_lags", -1, ValueError),
        ("n_lags", 2.0, TypeError),
        ("lag_shift", 0, ValueError),
        ("sttc_dt", np.inf, ValueError),
        ("duration", np.nan, ValueError),
    ],
)
def test_continuous_sttc_scalars(estimator, name, value, error):
    options = dict(n_lags=2, lag_shift=10, sttc_dt=1, duration=30)
    options[name] = value
    with pytest.raises(error, match=name):
        estimator(np.array([]), **options)


def test_sttc_validation_preserves_the_recording_boundary_in_numpy_precision():
    lag_shift = np.float32(0.05)
    duration = 20 * lag_shift
    acf = acfunc.acf_sttc(
        np.array([]), n_lags=20, lag_shift=lag_shift, sttc_dt=0.025, duration=duration
    )
    # A shift equal to the full duration is excluded by the reference estimator.
    assert acf.size == 20


def test_trial_sttc_requires_integer_time_arguments():
    trials = [np.array([1, 11])]
    with pytest.raises(TypeError, match="lag_shift"):
        acfunc.acf_sttc_trial_concat(
            trials, n_lags=1, lag_shift=10.0, sttc_dt=1, trial_duration=20, trial_spacing=30
        )
    with pytest.raises(ValueError, match="trial_spacing"):
        acfunc.acf_sttc_trial_avg(trials, n_lags=2, bin_width=10, sttc_dt=1, trial_spacing=0)


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("firing_rate_hz", -1, ValueError),
        ("tau_ms", 0, ValueError),
        ("alpha", 1, ValueError),
        ("alpha", -0.1, ValueError),
        ("duration_ms", np.inf, ValueError),
        ("seed", -1, ValueError),
        ("seed", True, TypeError),
    ],
)
def test_invalid_simulator_arguments(name, value, error):
    options = dict(firing_rate_hz=5, tau_ms=100, alpha=0.3, duration_ms=100)
    options[name] = value
    with pytest.raises(error, match=name):
        spike_utils.simulate_hawkes_thinning(**options)


def test_simulator_accepts_numpy_scalars_and_zero_rate():
    spikes = spike_utils.simulate_hawkes_thinning(
        firing_rate_hz=np.int32(0), tau_ms=np.float32(100), alpha=0,
        duration_ms=np.float64(500), seed=np.uint64(0),
    )
    assert spikes.size == 0


@pytest.mark.parametrize(
    ("fit", "data"),
    [
        (tau.fit_single_exp, np.ones(6)),
        (tau.fit_single_exp_2d, np.ones((2, 6))),
        (tau.fit_multi_exponential, np.ones(6)),
    ],
)
def test_boolean_start_index_is_an_api_error(fit, data):
    with pytest.raises(TypeError, match="start_index"):
        fit(data, start_index=True)


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("max_components", 5, ValueError),
        ("max_components", 2.0, TypeError),
        ("n_initializations", 0, ValueError),
        ("min_component_fraction", False, TypeError),
        ("min_component_fraction", 1, ValueError),
        ("min_tau", "0.5", TypeError),
        ("max_tau", -np.inf, ValueError),
        ("store_data", "False", TypeError),
        ("store_data", 1, TypeError),
    ],
)
def test_invalid_fit_configuration_raises_before_optimization(name, value, error):
    with pytest.raises(error, match=name):
        tau.fit_multi_exponential(np.ones(6), **{name: value})


def test_multi_exp_accepts_numpy_scalars_and_boolean_flag():
    acf = 0.7 * np.exp(-np.arange(20) / 4.0) + 0.05
    fit = tau.fit_multi_exponential(
        acf, start_index=np.int32(1), max_components=np.int64(1),
        min_component_fraction=np.float32(0.0), n_initializations=np.uint32(1),
        min_tau=np.float64(0.5), max_tau=np.int64(10), store_data=np.bool_(False),
    )
    assert fit.success
    assert fit.data is None
    np.testing.assert_allclose(fit.tau_eff, 4.0, rtol=1e-6)
