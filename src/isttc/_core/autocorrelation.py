"""
Functions to calculate autocorrelation function.

On continuous signal:
* using ACF equation (my_acf and my_autocorr replicate acf function from stattools),
* using iSTTC,

On trials:
* Pearsonr trial averaged (as in Murray et al, 2014),
* iSTTC trial averaged (with 0-padding),
* iSTTC trial concat (with 0-padding).
"""
import logging
import warnings
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import pearsonr, ConstantInputWarning

from .results import TrialACFResult
from .validation import validate_integer, validate_positive_real, validate_spike_times, validate_trials

logger = logging.getLogger(__name__)


def my_autocorr(signal_, lag_=1):
    """
    Manually computes autocorrelation at a specified lag for a 1D signal without using acf function. Just a sanity check.

    :param signal_: ndarray of shape (n_bins,),
        Binned spike train for which autocorrelation is computed.
    :param lag_: int,
        Lag at which to compute autocorrelation. Must be less than the length of the signal.

    :return:
        ac_lag : float,
            Autocorrelation value at the specified lag.
    """
    signal_mean = np.mean(signal_)
    denominator = sum((signal_ - signal_mean) ** 2)
    numerator_p1 = signal_[lag_:] - signal_mean
    numerator_p2 = signal_[:-lag_] - signal_mean
    numerator = sum(numerator_p1 * numerator_p2)
    ac_lag = numerator / denominator
    logger.debug("Autocorrelation at lag %s for %d bins is %s", lag_, len(signal_), ac_lag)
    return ac_lag


def my_acf(signal_, n_lags_=2):
    """
    Computes the autocorrelation function (ACF) of a 1D signal without using acf function. Just a sanity check.

    :param signal_: ndarray of shape (n_bins,),
        Binned spike train for which autocorrelation is computed.
    :param n_lags_: int,
        Number of lags to compute. If greater than or equal to signal length, it will be reduced to len(signal) - 1.

    :return:
        acf_result : ndarray of shape (n_lags_ + 1,),
            Autocorrelation values for lags 0 to n_lags_. The value at index 0 is always 1 (self-correlation).
            Subsequent values are computed using a custom correlation function.
    """
    acf_result = [1]
    if n_lags_ >= len(signal_):
        n_lags = n_lags_ - 1
        logger.debug("Reduced requested lags from %d to %d for %d bins", n_lags_, n_lags, len(signal_))
    else:
        n_lags = n_lags_

    for i in range(1, (n_lags + 1)):
        acf_result.append(my_autocorr(signal_, i))
    return np.array(acf_result)


def acf_pearsonr_trial_avg(
    binned_trials: np.ndarray,
    *,
    n_lags: int,
) -> TrialACFResult:
    """
    Trial-averaged autocorrelation using Pearson correlation coefficient (PearsonR).
    If autocorrelation at a specific time lag cannot be calculated, NaN is returned for that lag.

    :param binned_trials: ndarray of shape (n_trials, n_bins),
        Binned spiking data where each row represents a trial and each column a time bin.
    :param n_lags: int,
        Positive count of lags including zero. Uses the first n_lags bins of each trial.

    :return: TrialACFResult with the pairwise Pearson correlation matrix
        and the average at each lag. Undefined correlations are NaN.
    """
    n_lags = validate_integer("n_lags", n_lags, minimum=1)
    time_series_a = binned_trials[:, :n_lags]
    n_bins = time_series_a.shape[1]
    constant_pairs = 0
    acf_matrix = np.zeros((n_bins, n_bins))
    for i in np.arange(n_bins - 1):
        for j in np.arange(i + 1, n_bins):  # filling i-th row
            with warnings.catch_warnings():
                warnings.filterwarnings('error')
                try:
                    r, p = pearsonr(time_series_a[:, i], time_series_a[:, j])
                    acf_matrix[i, j] = r
                except ConstantInputWarning:
                    constant_pairs += 1
                    acf_matrix[i, j] = np.nan
    np.fill_diagonal(acf_matrix, 1)

    acf_average = np.zeros((n_bins,))
    undefined_lags = 0
    for i in range(n_bins):
        with warnings.catch_warnings():
            warnings.filterwarnings('error')
            try:
                acf_average[i] = np.nanmean(np.diag(acf_matrix, k=i))
            except RuntimeWarning:
                undefined_lags += 1
                acf_average[i] = np.nan

    logger.debug(
        "Pearson ACF over %d trials and %d bins had %d pairs with constant input and %d undefined lags",
        time_series_a.shape[0], n_bins, constant_pairs, undefined_lags,
    )
    return TrialACFResult(matrix=acf_matrix, average=acf_average)


def sttc_calculate_t(spiketrain_, n_spikes_, dt_, t_start_, t_stop_):
    """
    Computes the proportion of total recording time that lies within ±dt of any spike in the spike train.
    This is referred to as T in the STTC calculation.

    :param spiketrain_: list of float,
        Timestamps of spikes.
    :param n_spikes_: int,
        Total number of spikes in the spike train.
    :param dt_: float,
        Temporal window (half-width) around each spike to be considered as "tiled".
    :param t_start_: float,
        Start time of the recording window.
    :param t_stop_: float,
        End time of the recording window.

    :return:
        time_abs: float,
            Total duration of non-overlapping intervals within ±dt of all spikes.
        time_prop: float,
            Proportion of total time (relative to recording window) that is covered by the tiled intervals.
            Used as `T_A` or `T_B` in the STTC formula.
    """
    if n_spikes_ == 0:
        return 0, 0

    # Maximum possible time
    time_abs = 2 * n_spikes_ * dt_

    # Handle single spike case
    if n_spikes_ == 1:
        # Adjust for the first spike
        if spiketrain_[0] - t_start_ < dt_:
            time_abs += spiketrain_[0] - dt_ - t_start_
        # Adjust for the last spike
        if t_stop_ - spiketrain_[-1] < dt_:
            time_abs += t_stop_ - (spiketrain_[-1] + dt_)

    else:  # Multiple spikes case
        diff = np.diff(spiketrain_)
        idx = diff < (2 * dt_)
        time_abs -= 2 * idx.sum() * dt_ - diff[idx].sum()
        # Adjust for the first spike
        if spiketrain_[0] - t_start_ < dt_:
            time_abs += spiketrain_[0] - dt_ - t_start_
        # Adjust for the last spike
        if t_stop_ - spiketrain_[-1] < dt_:
            time_abs += t_stop_ - (spiketrain_[-1] + dt_)

    # Calculate the proportion of the total recording time
    time_prop = time_abs / (t_stop_ - t_start_)

    return time_abs, time_prop


def sttc_calculate_p(spiketrain_1_, spiketrain_2_, n_spikes_1_, n_spikes_2_, dt_):
    """
    Computes the number of spikes in the reference spike train that fall within ±dt of any spike in the target train.
    This count is used to calculate P in the STTC calculation.

    :param spiketrain_1_: list of float,
        Spike times of the reference train (the one being tested for spikes being within ±dt of any spike from the
        target train).
    :param spiketrain_2_: list of float,
        Spike times of the target train.
    :param n_spikes_1_: int,
        Number of spikes in the reference train.
    :param n_spikes_2_: int,
        Number of spikes in the target train.
    :param dt_: float,
        Temporal window (half-width) used to define spike proximity.

    :return:
        n_tiled_spikes: int,
            Total number of spikes in the reference train that fall within ±dt of at least one spike in the target train.
            Used as numerator to compute `P_A` or `P_B` in the STTC formula.
    """
    n_tiled_spikes = 0
    j = 0

    for i in range(n_spikes_1_):
        while j < n_spikes_2_:
            time_diff = spiketrain_1_[i] - spiketrain_2_[j]

            if np.abs(time_diff) <= dt_:  # Spike in train 2 within dt of train 1
                n_tiled_spikes += 1
                break
            elif time_diff < 0:  # Current spike in train 2 is too late
                break
            else:  # Current spike in train 2 is too early; move to next spike
                j += 1

    return n_tiled_spikes


def sttc(spiketrain_1_l_, spiketrain_2_l_, t_start_, t_stop_, dt_):
    """
    Computes the Spike Time Tiling Coefficient (STTC) between two spike trains as described in Cutts and Eglen, 2014.

    :param spiketrain_1_l_: list of float,
        Timestamps of spikes from first spike train.
    :param spiketrain_2_l_: list of float,
        Timestamps of spikes from second spike train.
    :param t_start_: float,
        Start time of the recording window (same units as spike times).
    :param t_stop_: float,
        End time of the recording window.
    :param dt_: float,
        Temporal window (half-width) within which spikes from one train are considered to be "tiled" by spikes from the other.

    :return:
        sttc_result : float,
            Spike Time Tiling Coefficient value in the range [-1, 1], if either spike train is empty, returns 0.
    """
    n_a, n_b = len(spiketrain_1_l_), len(spiketrain_2_l_)

    # Handle cases where one or both spike trains are empty
    if n_a == 0 or n_b == 0:
        return 0

    # Calculate tiling and proportion times for both spike trains
    time_a, t_a = sttc_calculate_t(spiketrain_1_l_, n_a, dt_, t_start_, t_stop_)
    time_b, t_b = sttc_calculate_t(spiketrain_2_l_, n_b, dt_, t_start_, t_stop_)

    # Calculate proportions of tiled spikes
    p_a = sttc_calculate_p(spiketrain_1_l_, spiketrain_2_l_, n_a, n_b, dt_) / n_a
    p_b = sttc_calculate_p(spiketrain_2_l_, spiketrain_1_l_, n_b, n_a, dt_) / n_b

    # Compute STTC result
    if t_a * p_b == 1 and t_b * p_a == 1:
        sttc_result = 1
    elif t_a * p_b == 1:
        sttc_result = 0.5 * (p_a - t_b) / (1 - p_a * t_b) + 0.5
    elif t_b * p_a == 1:
        sttc_result = 0.5 + 0.5 * (p_b - t_a) / (1 - p_b * t_a)
    else:
        sttc_result = 0.5 * (p_a - t_b) / (1 - p_a * t_b) + 0.5 * (p_b - t_a) / (1 - p_b * t_a)

    return sttc_result


def sttc_fixed_2t(spiketrain_1_l_, spiketrain_2_l_, dt_, t_a_, t_b_):
    """
    Calculate the Spike Time Tiling Coefficient (STTC) for two spike trains with fixed t_a and t_b.

    :param spiketrain_1_l_: list of float,
        Timestamps of spikes from first spike train.
    :param spiketrain_2_l_: list of float,
        Timestamps of spikes from second spike train.
    :param t_a_: float,
        Proportion of total time (relative to recording window) that is covered by the tiled intervals, T term for the
        first spike train.
    :param t_b_: float,
        Proportion of total time (relative to recording window) that is covered by the tiled intervals, T term for the
        second spike train.
    :param dt_: float,
        Temporal window (half-width) within which spikes from one train are considered to be "tiled" by spikes from the other.

    :return:
        sttc_result : float,
            Spike Time Tiling Coefficient value in the range [-1, 1], if either spike train is empty, returns 0.

    """
    n_a, n_b = len(spiketrain_1_l_), len(spiketrain_2_l_)

    # Return 0 if either of the spike trains is empty
    if n_a == 0 or n_b == 0:
        return 0

    # Calculate the proportions of tiled spikes
    p_a = sttc_calculate_p(spiketrain_1_l_, spiketrain_2_l_, n_a, n_b, dt_) / n_a
    p_b = sttc_calculate_p(spiketrain_2_l_, spiketrain_1_l_, n_b, n_a, dt_) / n_b

    # Compute STTC result based on t_a, t_b, and p_a, p_b
    if t_a_ * p_b == 1 and t_b_ * p_a == 1:
        sttc_result = 1
    elif t_a_ * p_b == 1:
        sttc_result = 0.5 * (p_a - t_b_) / (1 - p_a * t_b_) + 0.5
    elif t_b_ * p_a == 1:
        sttc_result = 0.5 + 0.5 * (p_b - t_a_) / (1 - p_b * t_a_)
    else:
        sttc_result = 0.5 * (p_a - t_b_) / (1 - p_a * t_b_) + 0.5 * (p_b - t_a_) / (1 - p_b * t_a_)

    return sttc_result


def _validate_sttc_times(lag_shift: float, sttc_dt: float, duration: float) -> None:
    """Keep the reference and fast estimators' time requirements identical."""
    validate_positive_real("lag_shift", lag_shift)
    validate_positive_real("sttc_dt", sttc_dt)
    validate_positive_real("duration", duration)


def acf_sttc(
    spike_times: ArrayLike,
    *,
    n_lags: int,
    lag_shift: float,
    sttc_dt: float,
    duration: float,
) -> NDArray[np.float64]:
    """
    Computes an autocorrelation function (ACF) using the Spike Time Tiling Coefficient (STTC).

    Use the same time unit for spike_times, lag_shift, sttc_dt and duration.
    The three time settings must be positive and finite.
    This implementation converts shifts to integers. Choose a time unit
    in which lag_shift is a whole number.

    :param spike_times: 1D finite, non-decreasing timestamps in [0, duration].
        Empty trains and repeated timestamps are allowed.
    :param n_lags: int,
        Non-negative number of shifts to compute.
    :param lag_shift: float,
        Size of each time shift (in the same units as `spike_times` and `sttc_dt`). Defines spacing between lags.
    :param sttc_dt: float,
        Temporal window (±dt) used in the STTC calculation.
    :param duration: float,
        Total duration of the spike train (same unit as `spike_times`).

    :return: One-dimensional float64 array of STTC values starting at lag zero.
    """
    n_lags = validate_integer("n_lags", n_lags, minimum=0)
    _validate_sttc_times(lag_shift, sttc_dt, duration)
    spike_times = validate_spike_times(spike_times, duration=duration)

    # Determine the shift values for the autocorrelation calculation
    if lag_shift * n_lags == duration:
        shifts = np.linspace(lag_shift, lag_shift * (n_lags - 1), n_lags - 1).astype(int)
    else:
        shifts = np.linspace(lag_shift, lag_shift * n_lags, n_lags).astype(int)
    logger.debug(
        "STTC ACF for %d spikes with %d shifts, lag_shift=%s, sttc_dt=%s, duration=%s",
        len(spike_times), len(shifts), lag_shift, sttc_dt, duration,
    )

    # Calculate the STTC for the original (unshifted) signal
    sttc_no_shift = sttc(spike_times, spike_times, t_start_=0, t_stop_=duration, dt_=sttc_dt)
    acf_l = [sttc_no_shift]

    # Iterate through each shift and calculate the STTC for shifted signals
    for shift in shifts:
        spike_1 = spike_times[spike_times >= shift]
        spike_2 = spike_times[spike_times < duration - shift]
        # align, only 1st
        spike_1_aligned = spike_1 - shift
        isttc = sttc(spike_1_aligned, spike_2, t_start_=0, t_stop_=duration - shift, dt_=sttc_dt)
        acf_l.append(isttc)

    return np.asarray(acf_l, dtype=np.float64)


def sttc_calculate_t_fast(spiketrain_, n_spikes_, dt_, t_start_, t_stop_):
    """
    Fast version of sttc_calculate_t using vectorised overlap calculation.

    Mirrors the reference function return values: absolute tiled time and
    tiled-time proportion.
    """
    if n_spikes_ == 0:
        return 0, 0

    spiketrain = np.asarray(spiketrain_, dtype=np.float64)
    time_abs = 2.0 * n_spikes_ * dt_

    if n_spikes_ > 1:
        diff = np.diff(spiketrain)
        overlap = diff < 2 * dt_
        time_abs -= 2 * dt_ * overlap.sum() - diff[overlap].sum()

    if spiketrain[0] - t_start_ < dt_:
        time_abs += spiketrain[0] - dt_ - t_start_
    if t_stop_ - spiketrain[-1] < dt_:
        time_abs += t_stop_ - (spiketrain[-1] + dt_)

    time_prop = time_abs / (t_stop_ - t_start_)
    return float(time_abs), float(time_prop)


def sttc_calculate_p_fast(spiketrain_1_, spiketrain_2_, n_spikes_1_, n_spikes_2_, dt_):
    """
    Fast version of sttc_calculate_p using np.searchsorted.

    Returns the number of spikes in the first train that are within +/-dt of
    any spike in the second train, matching sttc_calculate_p.
    """
    if n_spikes_1_ == 0 or n_spikes_2_ == 0:
        return 0

    spiketrain_1 = np.asarray(spiketrain_1_, dtype=np.float64)
    spiketrain_2 = np.asarray(spiketrain_2_, dtype=np.float64)
    lo = np.searchsorted(spiketrain_2, spiketrain_1 - dt_, side="left")
    hi = np.searchsorted(spiketrain_2, spiketrain_1 + dt_, side="right")
    return int((hi > lo).sum())


def acf_sttc_fast(
    spike_times: ArrayLike,
    *,
    n_lags: int,
    lag_shift: float,
    sttc_dt: float,
    duration: float,
) -> NDArray[np.float32]:
    """
    Fast autocorrelation using STTC.

    Uses np.searchsorted for the P term. Use the same time unit for
    spike_times, lag_shift, sttc_dt and duration. The three time settings
    must be positive and finite, and n_lags must be a non-negative integer.

    :param spike_times: 1D finite, non-decreasing timestamps in [0, duration].
        Empty trains and repeated timestamps are allowed.
    :return: One-dimensional float32 array of STTC values starting at lag zero.
    """
    n_lags = validate_integer("n_lags", n_lags, minimum=0)
    _validate_sttc_times(lag_shift, sttc_dt, duration)
    spikes = validate_spike_times(spike_times, duration=duration).astype(np.float64, copy=False)
    logger.debug(
        "Fast STTC ACF for %d spikes with %d shifts, lag_shift=%s, sttc_dt=%s, duration=%s",
        len(spikes), n_lags, lag_shift, sttc_dt, duration,
    )
    acf = np.full(n_lags + 1, np.nan, dtype=np.float32)
    acf[0] = 0.0 if len(spikes) == 0 else 1.0

    for k in range(1, n_lags + 1):
        shift = k * lag_shift
        t_stop = duration - shift
        if t_stop <= 0:
            acf[k] = 0.0
            continue

        spike_1 = spikes[spikes >= shift] - shift
        spike_2 = spikes[spikes < t_stop]
        n_a, n_b = len(spike_1), len(spike_2)
        if n_a == 0 or n_b == 0:
            acf[k] = 0.0
            continue

        _, t_a = sttc_calculate_t_fast(spike_1, n_a, sttc_dt, 0, t_stop)
        _, t_b = sttc_calculate_t_fast(spike_2, n_b, sttc_dt, 0, t_stop)
        p_a = sttc_calculate_p_fast(spike_1, spike_2, n_a, n_b, sttc_dt) / n_a
        p_b = sttc_calculate_p_fast(spike_2, spike_1, n_b, n_a, sttc_dt) / n_b

        d1 = 1.0 - p_a * t_b
        d2 = 1.0 - p_b * t_a
        t1 = (p_a - t_b) / d1 if abs(d1) > 1e-10 else np.nan
        t2 = (p_b - t_a) / d2 if abs(d2) > 1e-10 else np.nan
        acf[k] = float(0.5 * (t1 + t2))

    return acf


def acf_sttc_trial_concat(
    trials: Sequence[ArrayLike],
    *,
    n_lags: int,
    lag_shift: int,
    sttc_dt: int,
    trial_duration: int,
    trial_spacing: int,
) -> NDArray[np.float64]:
    """
    Compute STTC across concatenated trials after shifting within each trial.

    Choose trial_spacing large enough to separate spikes in consecutive trials.
    The tiled time fraction excludes the gaps between trials. Use the same
    time unit for all timestamps, shifts, windows, durations and spacing.
    All time settings must be positive integers.

    :param trials: At least one 1D train of finite, non-decreasing timestamps
        in [0, trial_duration]. Empty trials and repeated timestamps are allowed.
    :param n_lags: Non-negative integer number of shifts.
    :param lag_shift: int, shift for a time lag (in time points).
    :param sttc_dt: int, dt parameter for STTC calculation (in time points).
    :param trial_duration: int, len of a trial (in time points). All trials have the same length.
    :param trial_spacing: Time between consecutive trial starts after concatenation.
    :return: One-dimensional float64 array of STTC values starting at lag zero.
    """
    n_lags = validate_integer("n_lags", n_lags, minimum=0)
    lag_shift = validate_integer("lag_shift", lag_shift, minimum=1)
    sttc_dt = validate_integer("sttc_dt", sttc_dt, minimum=1)
    trial_duration = validate_integer("trial_duration", trial_duration, minimum=1)
    trial_spacing = validate_integer("trial_spacing", trial_spacing, minimum=1)
    trials = validate_trials(trials, trial_duration=trial_duration)

    def concatenate_trials_with_padding(spike_train_l, padding_len):
        concatenated = np.asarray(spike_train_l[0])
        for idx_spike_train, spike_train in enumerate(spike_train_l[1:], start=1):
            concatenated = np.hstack((concatenated, np.asarray(spike_train) + idx_spike_train * padding_len))
        return concatenated

    def calculate_t_term(spike_train_l, trial_len, dt):
        abs_time_sum = sum(sttc_calculate_t(spike_train, len(spike_train), dt, 0, trial_len)[0]
                           for spike_train in spike_train_l)
        return abs_time_sum / (len(spike_train_l) * trial_len)

    logger.debug(
        "Concatenated STTC ACF over %d trials with n_lags=%d, lag_shift=%s, "
        "sttc_dt=%s, trial_duration=%s, trial_spacing=%s",
        len(trials), n_lags, lag_shift, sttc_dt, trial_duration, trial_spacing,
    )

    # calculate for the non-shifted signal (lag 0)
    spike_train_concat = concatenate_trials_with_padding(trials, trial_spacing)
    time_proc_sum = calculate_t_term(trials, trial_duration, sttc_dt)
    sttc_no_shift = sttc_fixed_2t(spike_train_concat, spike_train_concat, dt_=sttc_dt,
                                  t_a_=time_proc_sum, t_b_=time_proc_sum)
    acf_l = [sttc_no_shift]

    # generate signal shifts
    if lag_shift * n_lags == trial_duration:
        shifts_l = np.linspace(lag_shift, lag_shift * (n_lags - 1), n_lags - 1).astype(int)
    else:
        shifts_l = np.linspace(lag_shift, lag_shift * n_lags, n_lags).astype(int)

    # calculated for shifted signal
    for shift in shifts_l:
        # Get shifted spike trains
        spike_train_1_shifted_l, spike_train_2_shifted_l = [], []
        for idx, trial in enumerate(trials, start=0):
            spike_train_1_shifted_l.append(list(trial[trial >= shift] - shift))
            spike_train_2_shifted_l.append(list(trial[trial < trial_duration - shift]))
        # Concatenate shifted spike trains
        spike_trial_1_concat = concatenate_trials_with_padding(spike_train_1_shifted_l, trial_spacing)
        spike_trial_2_concat = concatenate_trials_with_padding(spike_train_2_shifted_l, trial_spacing)
        # Calculate T term for sttc
        time_prop_sum_shift_1 = calculate_t_term(spike_train_1_shifted_l, trial_duration - shift, sttc_dt)
        time_prop_sum_shift_2 = calculate_t_term(spike_train_2_shifted_l, trial_duration - shift, sttc_dt)
        # Calculate sttc for the shifted signals
        isttc = sttc_fixed_2t(spike_trial_1_concat, spike_trial_2_concat, dt_=sttc_dt,
                              t_a_=time_prop_sum_shift_1, t_b_=time_prop_sum_shift_2)
        acf_l.append(isttc)

    return np.asarray(acf_l, dtype=np.float64)


def get_lag_arrays(spike_train_l_: list, lag_1_idx_: int, lag_2_idx_: int, lag_shift_: int, zero_padding_len_: int):
    """
    Prepares spike arrays for acf_sttc_trial_avg.

    :param spike_train_l_: list of spike trains, every element of the list contains spikes from 1 trial, length of the
    list is equal to the number of trials. Spike times are realigned (each trial starts at time 0).
    :param lag_1_idx_: int, index for the first lag.
    :param lag_2_idx_: int, index for the first lag.
    :param lag_shift_: int, shift for a time lag (in time points)
    :param zero_padding_len_: int, len of zero padding (in time points).
    :return: Two 1D arrays containing spike times for lag 1 and lag 2.
    """

    def extract_lag(spike_train: np.ndarray, lag_idx: int, lag_shift: int) -> np.ndarray:
        """Extract spikes corresponding to a specific lag."""
        start = lag_idx * lag_shift
        end = start + lag_shift
        return spike_train[(spike_train > start) & (spike_train <= end)]

    def add_spacing(lag_list: list, spacing: int) -> list:
        """Add zero-padding spacing to lag arrays."""
        return [lag + i * spacing for i, lag in enumerate(lag_list)]

    # Extract spikes for both lags
    first_lag_l = [extract_lag(trial, lag_1_idx_, lag_shift_) for trial in spike_train_l_]
    second_lag_l = [extract_lag(trial, lag_2_idx_, lag_shift_) for trial in spike_train_l_]

    # Add padding zeros
    first_lag_spaced = add_spacing(first_lag_l, zero_padding_len_)
    second_lag_spaced = add_spacing(second_lag_l, zero_padding_len_)

    # Flatten arrays to 1D
    lag1_l = np.hstack(first_lag_spaced).tolist() if first_lag_spaced else []
    lag2_l = np.hstack(second_lag_spaced).tolist() if second_lag_spaced else []
    return lag1_l, lag2_l


def acf_sttc_trial_avg(
    trials: Sequence[ArrayLike],
    *,
    n_lags: int,
    bin_width: int,
    sttc_dt: int,
    trial_spacing: int,
) -> TrialACFResult:
    """
    Compute trial-averaged STTC across the first n_lags bins of each trial.

    The tiled time fraction excludes gaps between bins. Use the same time
    unit for trial timestamps, bin_width, sttc_dt and trial_spacing. All
    time settings must be positive integers.

    :param trials: At least one 1D train of finite, non-negative, non-decreasing
        trial-relative timestamps. Empty trials and repeated timestamps are allowed.
    :param n_lags: Positive count of output lags, including lag zero.
    :param bin_width: Width of each time bin in spike time units.
    :param sttc_dt: int, dt parameter for STTC calculation
    :param trial_spacing: Time between consecutive trial starts in the pooled bins.
    :return: TrialACFResult with the pairwise STTC matrix and the average at each lag.
    """
    n_lags = validate_integer("n_lags", n_lags, minimum=1)
    bin_width = validate_integer("bin_width", bin_width, minimum=1)
    sttc_dt = validate_integer("sttc_dt", sttc_dt, minimum=1)
    trial_spacing = validate_integer("trial_spacing", trial_spacing, minimum=1)
    trials = validate_trials(trials)

    def extract_lag(spike_train: np.ndarray, lag_idx: int, lag_shift: int) -> np.ndarray:
        """Extract spikes corresponding to a specific lag."""
        start = lag_idx * lag_shift
        end = start + lag_shift
        return spike_train[(spike_train > start) & (spike_train <= end)]

    def calculate_t_term(spike_train_l, trial_len, dt):
        abs_time_sum = sum(sttc_calculate_t(spike_train, len(spike_train), dt, 0, trial_len)[0]
                           for spike_train in spike_train_l)
        return abs_time_sum / (len(spike_train_l) * trial_len)

    logger.debug(
        "Trial-averaged STTC ACF over %d trials with n_lags=%d, bin_width=%s, "
        "sttc_dt=%s, trial_spacing=%s",
        len(trials), n_lags, bin_width, sttc_dt, trial_spacing,
    )
    acf_matrix = np.zeros((n_lags, n_lags))

    for i in np.arange(n_lags - 1):
        for j in np.arange(i + 1, n_lags):  # filling i-th row
            # get arrays for T term calculation - without zero padding
            # Extract spikes for both lags
            first_lag_l = [extract_lag(trial, i, bin_width) for trial in trials]
            second_lag_l = [extract_lag(trial, j, bin_width) for trial in trials]
            first_lag_l_aligned = [trial - bin_width * i for trial in first_lag_l]
            first_lag_2_aligned = [trial - bin_width * j for trial in second_lag_l]
            l1_t = calculate_t_term(first_lag_l_aligned, bin_width, sttc_dt)
            l2_t = calculate_t_term(first_lag_2_aligned, bin_width, sttc_dt)

            # get arrays for sttc - with zero padding
            lag_1_spikes_l, lag_2_spikes_l = get_lag_arrays(trials, i, j,
                                                            lag_shift_=bin_width, zero_padding_len_=trial_spacing)
            l1_aligned = [spike - bin_width * i for spike in lag_1_spikes_l]
            l2_aligned = [spike - bin_width * j for spike in lag_2_spikes_l]
            sttc_lag = sttc_fixed_2t(l1_aligned, l2_aligned, sttc_dt, t_a_=l1_t, t_b_=l2_t)
            acf_matrix[i, j] = sttc_lag

    np.fill_diagonal(acf_matrix, 1)

    acf_average = np.zeros((n_lags,))
    for i in range(n_lags):
        acf_average[i] = np.nanmean(np.diag(acf_matrix, k=i))

    return TrialACFResult(matrix=acf_matrix, average=acf_average)
