import numpy as np
import pytest

from isttc.spike_utils import bin_spike_train, bin_trials


@pytest.mark.parametrize("scale", [0.001, 1, 30], ids=["seconds", "milliseconds", "30kHz-samples"])
def test_binning_uses_input_time_units(scale):
    spikes = np.array([0, 49, 50, 60, 99, 125, 150]) * scale
    counts = bin_spike_train(spikes, bin_width=50 * scale, duration=150 * scale)
    np.testing.assert_array_equal(counts, [2, 3, 2])

    trials = bin_trials([spikes, []], bin_width=50 * scale, trial_duration=150 * scale)
    np.testing.assert_array_equal(trials, [counts, [0, 0, 0]])


def test_binning_keeps_full_bins_despite_fractional_roundoff():
    counts = bin_spike_train([0.05, 0.15, 0.25], bin_width=0.1, duration=0.3)
    np.testing.assert_array_equal(counts, [1, 1, 1])


def test_spikes_on_bin_edges_stay_in_the_same_bins_after_unit_conversion():
    spikes_ms = np.arange(0, 1000, 100)
    counts_ms = bin_spike_train(spikes_ms, bin_width=100, duration=1000)
    counts_s = bin_spike_train(spikes_ms / 1000, bin_width=0.1, duration=1)
    np.testing.assert_array_equal(counts_ms, np.ones(10, dtype=int))
    np.testing.assert_array_equal(counts_s, counts_ms)


def test_binning_respects_recording_duration_and_drops_partial_bin():
    # As in numpy.histogram, the last complete bin includes its right edge.
    counts = bin_spike_train([0, 1, 10, 20, 21, 22], bin_width=10, duration=25)
    np.testing.assert_array_equal(counts, [2, 2])
    np.testing.assert_array_equal(bin_spike_train([], bin_width=10, duration=25), [0, 0])


@pytest.mark.parametrize("width", [0, -1, np.inf, np.nan])
def test_invalid_bin_width(width):
    with pytest.raises(ValueError, match="bin_width"):
        bin_spike_train([], bin_width=width, duration=10)


@pytest.mark.parametrize("duration", [-1, np.inf, np.nan])
def test_invalid_duration(duration):
    with pytest.raises(ValueError, match="duration"):
        bin_trials([[]], bin_width=1, trial_duration=duration)
