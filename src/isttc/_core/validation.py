"""Shared checks for scalar arguments, spike timestamps and trials.

Accept Python and NumPy scalars. Check types before conversion so that
booleans, numeric strings and integral floats cannot stand in for integers.
"""

import math
from typing import Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike

IntegerScalar = Union[int, np.integer]
RealScalar = Union[IntegerScalar, float, np.floating]


def _is_integer(value: object) -> bool:
    # bool subclasses int, and NumPy classifies timedelta64 as an integer.
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64))


def validate_integer(
    name: str, value: IntegerScalar, *, minimum: int, maximum: Optional[int] = None
) -> int:
    """Return a Python integer within the inclusive bounds."""
    if not _is_integer(value):
        raise TypeError(f"{name} must be an integer")
    number = int(value)
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return number


def validate_real(name: str, value: RealScalar) -> None:
    """Check finiteness without changing the precision used for time arithmetic."""
    if not (_is_integer(value) or isinstance(value, (float, np.floating))):
        raise TypeError(f"{name} must be a real number")
    try:
        finite = math.isfinite(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not finite:
        raise ValueError(f"{name} must be finite")


def validate_positive_real(name: str, value: RealScalar) -> None:
    """Check that a real scalar is finite and greater than zero."""
    validate_real(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def validate_boolean(name: str, value: Union[bool, np.bool_]) -> bool:
    """Accept only Python and NumPy booleans."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean")
    return bool(value)


def validate_spike_times(
    spike_times: ArrayLike,
    *,
    duration: Optional[RealScalar] = None,
    allow_negative: bool = False,
    name: str = "spike_times",
) -> np.ndarray:
    """Return one ordered spike train without sorting, deduplicating or changing its dtype.

    An empty train represents silence. A supplied duration is an inclusive
    validation bound, independent of how each estimator selects its windows.
    """
    # NumPy promotes booleans mixed with numbers to 0 or 1 during conversion.
    if isinstance(spike_times, (list, tuple)) and any(
        isinstance(value, (bool, np.bool_)) for value in spike_times
    ):
        raise TypeError(f"{name} must not contain boolean timestamps")
    try:
        times = np.asarray(spike_times)
    except ValueError as error:
        raise ValueError(f"{name} must be one-dimensional") from error
    if times.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain integer or floating-point timestamps")
    if times.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if times.size == 0:
        return times
    if times.dtype.kind == "f" and not np.all(np.isfinite(times)):
        raise ValueError(f"{name} must contain only finite timestamps")
    # Subtracting adjacent unsigned timestamps can hide a decrease.
    if np.any(times[1:] < times[:-1]):
        raise ValueError(f"{name} must be sorted in non-decreasing order")
    if not allow_negative and times[0] < 0:
        raise ValueError(f"{name} must contain only non-negative timestamps")
    if duration is not None and times[-1] > duration:
        raise ValueError(f"{name} must not exceed the duration ({duration})")
    return times


def validate_trials(
    trials: Sequence[ArrayLike], *, trial_duration: Optional[RealScalar] = None
) -> list[np.ndarray]:
    """Validate trial-relative spike trains in order, retaining silent trials."""
    if isinstance(trials, (str, bytes)) or not isinstance(trials, (Sequence, np.ndarray)):
        raise TypeError("trials must be a sequence of spike trains")
    if isinstance(trials, np.ndarray) and trials.ndim == 0:
        raise ValueError("trials must be a collection of spike trains")
    if len(trials) == 0:
        raise ValueError("trials must contain at least one spike train")
    return [
        validate_spike_times(trial, duration=trial_duration, name=f"trials[{index}]")
        for index, trial in enumerate(trials)
    ]
