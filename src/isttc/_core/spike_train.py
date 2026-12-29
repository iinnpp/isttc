from random import randrange
from typing import Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike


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

    :param firing_rate_hz: stationary firing rate in Hz
    :param tau_ms: target time constant, ms
    :param alpha: kernel integral (<1 for stability), means excitation strength
    :param duration_ms: total sim time, ms
    :param seed: seed for random generator
    :return: 1D array of spike times in milliseconds.
    """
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


def _bin_edges(duration: float, bin_width: float) -> np.ndarray:
    """Build complete bins in the same time units as the spike timestamps."""
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("bin_width must be positive and finite")
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("duration must be non-negative and finite")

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
    verbose: bool = False,
) -> np.ndarray:
    """Count spikes in complete bins starting at zero.

    Use the same time unit for spike_times, bin_width and duration. For sample
    indices, give both bin_width and duration in samples. The final complete
    bin includes its right edge, as in numpy.histogram. Any partial bin is dropped.
    """
    edges = _bin_edges(duration, bin_width)
    counts, _ = np.histogram(spike_times, bins=edges)
    if verbose:
        print(f"Bin width {bin_width}, {len(counts)} bins, {counts.sum()} spikes")
    return counts


def get_trials(
    spike_times: np.ndarray,
    *,
    duration: int,
    n_trials: int,
    trial_duration: int,
    verbose: bool = False,
) -> list[np.ndarray]:
    """Sample trial windows and return spikes relative to each window start.

    Recording and trial durations are integer counts in the time units of
    spike_times. Windows can overlap and exclude their right endpoint.
    """
    starts = [randrange(0, duration - trial_duration + 1) for _ in range(n_trials)]
    if verbose:
        print(f"Trial duration {trial_duration}, {n_trials} trial starts {starts}")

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

    Use the same time unit for trial-relative timestamps, trial_duration
    and bin_width. Bin boundaries follow bin_spike_train.
    """
    edges = _bin_edges(trial_duration, bin_width)
    return np.asarray([np.histogram(trial, bins=edges)[0] for trial in trials])


def get_lv(spike_times: ArrayLike, *, verbose: bool = False) -> float:
    """
    Calculate Local Variation (Lv) based on Shinomoto, 2009.

    :param spike_times: Ordered spike timestamps in any consistent time unit.
    :param verbose: bool, default False, diagnostic printout if True, silent otherwise
    :return: float, Lv. If spike train contains < 3 spikes -> lv = np.nan.
    """
    unit_spikes_ = np.asarray(spike_times)
    isi = np.diff(unit_spikes_)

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
        if verbose:
            print('n_isi < 2: skipping the unit...')

    return lv
