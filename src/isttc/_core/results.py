"""Result types exposed by the public iSTTC modules."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


class TrialACFResult(NamedTuple):
    """Pairwise correlations across trials and their average at each lag.

    The upper triangle of ``matrix`` contains the correlation between each
    pair of time bins. ``average[k]`` is the mean of diagonal k, ignoring NaNs.
    The fields can also be unpacked in the order ``matrix, average``.
    """

    matrix: NDArray[np.float64]
    average: NDArray[np.float64]
