import logging
from random import randrange
from typing import Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike

from .validation import (
    validate_integer,
    validate_positive_real,
    validate_real,
    validate_spike_times,
    validate_trials,
)

logger = logging.getLogger(__name__)


def simulate_hawkes_thinning(
    *,
    firing_rate_hz: float,
    tau_ms: float,
    alpha: float,
    duration_ms: float,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Simulate 1D Hawkes point process with exponential kernel using Ogata's thinning.

    :param firing_rate_hz: non-negative stationary firing rate in Hz
    :param tau_ms: positive target time constant, ms
    :param alpha: kernel integral in [0, 1), representing excitation strength
    :param duration_ms: positive total simulation time, ms
    :param seed: optional non-negative integer seed for the random generator
    :return: 1D array of spike times in milliseconds.
    """
    validate_real("firing_rate_hz", firing_rate_hz)
    if firing_rate_hz < 0:
        raise ValueError("firing_rate_hz must be non-negative")
    validate_positive_real("tau_ms", tau_ms)
    validate_real("alpha", alpha)
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    validate_positive_real("duration_ms", duration_ms)
    if seed is not None:
        seed = validate_integer("seed", seed, minimum=0)

    rng = np.random.default_rng(seed)
    tau_kernel_ms = tau_ms * (1 - alpha) # internal tau for generation
    tau = tau_kernel_ms / 1000.0
    mu = firing_rate_hz * (1 - alpha)  # baseline intensity (hz)

    t = 0.0
    events = []
    # current kernel sum K = sum_i (alpha/tau e^{-(t - t_i)/tau})
    K = 0.0

    # convert to sec for intensity calc
    T_sec = duration_ms / 1000.0

    while True:
        lambda_upper = mu + K  # global upper‐bound on intensity
        if lambda_upper <= 0:
            break
        # draw next candidate time increment (sec)
        w = rng.exponential(1.0 / lambda_upper)
        t += w
        if t >= T_sec:
            break
        # decay K over interval w
        K *= np.exp(-w / tau)
        # actual intensity at new t
        lambda_t = mu + K
        if rng.random() < lambda_t / lambda_upper:
            # accept
            events.append(t * 1000.0)  # store in ms
            # add kernel jump alpha/tau at event
            K += alpha / tau

    return np.array(events)


def _bin_edges(duration: float, bin_width: float, *, duration_name: str = "duration") -> np.ndarray:
    """Build complete bins in the same time units as the spike timestamps."""
    validate_positive_real("bin_width", bin_width)
    validate_real(duration_name, duration)
    if duration < 0:
        raise ValueError(f"{duration_name} must be non-negative")

    # Keep a complete final bin when division rounds down, e.g. 0.3 / 0.1.
    n_bins = int(np.nextafter(duration / bin_width, np.inf))
    edges = np.arange(n_bins + 1, dtype=float) * bin_width
    if n_bins and not float(bin_width).is_integer():
        # A timestamp of 0.3 s can land one float below 3 * 0.1 s.
        # Allow that one-step difference towards the included side of each bin.
        edges[1:-1] = np.nextafter(edges[1:-1], 0.0)
        edges[-1] = min(duration, np.nextafter(edges[-1], np.inf))
    return edges


def bin_spike_train(
    spike_times: ArrayLike,
    *,
    bin_width: float,
    duration: float,
) -> np.ndarray:
    """Count spikes in complete bins starting at zero.

    Supply a 1D train of finite, non-decreasing timestamps in [0, duration].
    Repeated timestamps count separately. An empty train gives zero counts.
    Use the same time unit for spike_times, bin_width and duration. For sample
    indices, give both bin_width and duration in samples. The final complete
    bin includes its right edge, as in numpy.histogram. Any partial bin is dropped.
    """
    edges = _bin_edges(duration, bin_width)
    spike_times = validate_spike_times(spike_times, duration=duration)
    counts, _ = np.histogram(spike_times, bins=edges)
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("Binned %d spikes into %d bins of width %s", counts.sum(), len(counts), bin_width)
    return counts


def get_trials(
    spike_times: ArrayLike,
    *,
    duration: int,
    n_trials: int,
    trial_duration: int,
) -> list[np.ndarray]:
    """Sample trial windows and return spikes relative to each window start.

    Supply a 1D train of finite, non-decreasing timestamps in [0, duration].
    Repeated timestamps and empty trials are preserved.
    Both durations and n_trials must be positive integers. Durations use
    the time units of spike_times. Windows can overlap and exclude their
    right endpoint.
    """
    duration = validate_integer("duration", duration, minimum=1)
    n_trials = validate_integer("n_trials", n_trials, minimum=1)
    trial_duration = validate_integer("trial_duration", trial_duration, minimum=1)
    spike_times = validate_spike_times(spike_times, duration=duration)
    starts = [randrange(0, duration - trial_duration + 1) for _ in range(n_trials)]
    logger.debug(
        "Sampling %d trials of duration %s from a recording of duration %s",
        n_trials, trial_duration, duration,
    )

    trials = []
    for start in starts:
        mask = (spike_times >= start) & (spike_times < start + trial_duration)
        trials.append(spike_times[mask] - start)
    return trials


def bin_trials(
    trials: Sequence[ArrayLike],
    *,
    bin_width: float,
    trial_duration: float,
) -> np.ndarray:
    """Count spikes in complete bins, with one row per trial.

    Supply at least one 1D train of finite, non-decreasing timestamps in
    [0, trial_duration]. Empty trials yield rows of zeros. Repeats count separately.
    Use the same time unit for trial-relative timestamps, trial_duration
    and bin_width. Bin boundaries follow bin_spike_train.
    """
    edges = _bin_edges(trial_duration, bin_width, duration_name="trial_duration")
    trials = validate_trials(trials, trial_duration=trial_duration)
    return np.asarray([np.histogram(trial, bins=edges)[0] for trial in trials])


def get_lv(spike_times: ArrayLike) -> float:
    """
    Calculate Local Variation (Lv) based on Shinomoto, 2009.

    :param spike_times: 1D finite, non-decreasing timestamps in any consistent
        time unit. Negative timestamps and repeated values are allowed.
    :return: float, Lv. If spike train contains < 3 spikes -> lv = np.nan.
    """
    spike_times = validate_spike_times(spike_times, allow_negative=True)
    isi = np.diff(spike_times)

    n_isi = len(isi)
    if n_isi > 1:
        sum_ = 0
        for isi_idx_, isi_ in enumerate(isi[:-1]):
            top = isi[isi_idx_] - isi[isi_idx_+1]
            bottom = isi[isi_idx_] + isi[isi_idx_ + 1]
            if bottom == 0:
                sum_ = sum_
            else:
                sum_ = sum_ + (top / bottom) ** 2
        lv = (3/(n_isi - 1)) * sum_
    else:
        lv = np.nan
        logger.debug("Local variation is undefined for fewer than three spikes")

    return lv
