"""Spike and trial input contracts across estimators and spike utilities."""

import numpy as np
import pytest

from isttc import acfunc, spike_utils
from isttc._core.validation import validate_spike_times, validate_trials


CONTINUOUS = dict(n_lags=2, lag_shift=10, sttc_dt=1, duration=30)
CONCAT = dict(n_lags=2, lag_shift=10, sttc_dt=1, trial_duration=30, trial_spacing=40)
AVERAGE = dict(n_lags=3, bin_width=10, sttc_dt=1, trial_spacing=40)
BIN_TRIALS = dict(bin_width=10, trial_duration=30)

RECORDING_CALLS = [
    (acfunc.acf_sttc, CONTINUOUS),
    (acfunc.acf_sttc_fast, CONTINUOUS),
    (spike_utils.bin_spike_train, dict(bin_width=10, duration=30)),
    (spike_utils.get_trials, dict(duration=30, n_trials=1, trial_duration=30)),
]
TRIAL_CALLS = [
    (acfunc.acf_sttc_trial_concat, CONCAT),
    (acfunc.acf_sttc_trial_avg, AVERAGE),
    (spike_utils.bin_trials, BIN_TRIALS),
]


@pytest.mark.parametrize("dtype", [np.int32, np.uint64, np.float32, np.float64])
def test_validate_spike_times_keeps_dtype_and_duplicates(dtype):
    spikes = np.array([0, 2, 2, 30], dtype=dtype)
    spikes.setflags(write=False)
    result = validate_spike_times(spikes, duration=30)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, [0, 2, 2, 30])


@pytest.mark.parametrize(
    "values",
    [
        np.array([False, True]),
        [True, 2],
        (np.bool_(True), 2.0),
        [1 + 0j],
        ["1", "2"],
        [None],
        [np.timedelta64(1, "ms")],
    ],
)
def test_spike_times_require_numeric_timestamps_before_fast_float_conversion(values):
    with pytest.raises(TypeError, match="spike_times"):
        acfunc.acf_sttc_fast(values, **CONTINUOUS)


@pytest.mark.parametrize("values", [1, np.array(3.0), [[1, 2]], [[1], [2, 3]]])
def test_spike_train_must_be_one_dimensional(values):
    with pytest.raises(ValueError, match="spike_times.*one-dimensional"):
        spike_utils.bin_spike_train(values, bin_width=10, duration=30)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_timestamps_are_invalid_even_without_duration(invalid):
    with pytest.raises(ValueError, match="spike_times.*finite"):
        spike_utils.get_lv([1, invalid, 3])


@pytest.mark.parametrize(("function", "options"), RECORDING_CALLS + [(spike_utils.get_lv, {})])
def test_unsorted_unsigned_spikes_are_rejected_without_sorting(function, options):
    spikes = np.array([1, 25, 11], dtype=np.uint32)
    with pytest.raises(ValueError, match="spike_times.*non-decreasing"):
        function(spikes, **options)
    np.testing.assert_array_equal(spikes, [1, 25, 11])


@pytest.mark.parametrize(("function", "options"), RECORDING_CALLS)
def test_recording_bounds_are_inclusive_and_empty_trains_are_valid(function, options):
    function([], **options)
    function((0, 10, 10, 30), **options)
    for spikes in ([-1, 10], [10, 31]):
        with pytest.raises(ValueError, match="spike_times"):
            function(spikes, **options)


def test_lv_preserves_repeats_and_accepts_arbitrary_time_origins():
    assert np.isnan(spike_utils.get_lv([]))
    assert spike_utils.get_lv([-10, 0, 0, 14]) == pytest.approx(3.0)


def test_repeated_timestamps_survive_trial_sampling_and_binning():
    trials = spike_utils.get_trials([1, 1, 25], duration=30, n_trials=1, trial_duration=30)
    np.testing.assert_array_equal(trials[0], [1, 1, 25])
    np.testing.assert_array_equal(spike_utils.bin_trials(trials, **BIN_TRIALS), [[2, 0, 1]])


@pytest.mark.parametrize(("function", "options"), TRIAL_CALLS)
def test_trial_collection_requires_at_least_one_trial_but_all_can_be_silent(function, options):
    with pytest.raises(ValueError, match="trials.*at least one"):
        function([], **options)
    function([[], []], **options)
    function(np.array([[0, 1, 1], [2, 12, 30]]), **options)


@pytest.mark.parametrize(("function", "options"), TRIAL_CALLS)
def test_invalid_trial_reports_its_index(function, options):
    for invalid in ([-1], [2, 1], [np.nan], [[1, 2]]):
        with pytest.raises(ValueError, match=r"trials\[1\]"):
            function([[], invalid], **options)
    with pytest.raises(TypeError, match=r"trials\[1\]"):
        function([[], None], **options)


def test_only_explicit_trial_duration_limits_timestamps():
    trials = [[1, 11, 25, 31]]
    for function, options in [
        (spike_utils.bin_trials, BIN_TRIALS),
        (acfunc.acf_sttc_trial_concat, CONCAT),
    ]:
        with pytest.raises(ValueError, match=r"trials\[0\].*duration"):
            function(trials, **options)
    # The requested lag range does not determine the recording duration.
    acfunc.acf_sttc_trial_avg(trials, **AVERAGE)


def test_silent_trial_contributes_to_both_sttc_estimators():
    trials = ([1, 11, 25], [])
    concatenated = acfunc.acf_sttc_trial_concat(trials, **CONCAT)
    averaged = acfunc.acf_sttc_trial_avg(trials, **AVERAGE)
    counts = spike_utils.bin_trials(trials, **BIN_TRIALS)
    np.testing.assert_allclose(concatenated, [1, 8 / 19, -0.1])
    np.testing.assert_allclose(averaged.average, [1, 0.45, -0.1])
    np.testing.assert_array_equal(counts, [[1, 1, 1], [0, 0, 0]])


@pytest.mark.parametrize(
    ("trials", "error"), [(None, TypeError), ("12", TypeError), (np.array(1), ValueError)]
)
def test_invalid_trial_collections(trials, error):
    with pytest.raises(error, match="trials"):
        validate_trials(trials)
