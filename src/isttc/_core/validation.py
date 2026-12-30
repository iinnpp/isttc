"""Shared checks for scalar arguments at iSTTC entry points.

Accept Python and NumPy scalars. Check types before conversion so that
booleans, numeric strings and integral floats cannot stand in for integers.
"""

import math
from typing import Optional, Union

import numpy as np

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
