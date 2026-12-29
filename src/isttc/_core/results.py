"""Result types exposed by the public iSTTC modules."""

from dataclasses import dataclass
from enum import Enum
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


class SingleExpParameters(NamedTuple):
    """Parameters in the order expected by ``model(x, *parameters)``.

    The offset is the model's third parameter. For ``func_single_exp`` the
    additive baseline is ``amplitude * offset``.
    """

    amplitude: float
    tau: float
    offset: float


@dataclass(frozen=True)
class ConfidenceInterval:
    """Two-sided interval with its coverage level and estimation method."""

    lower: float
    upper: float
    level: float
    method: str


class FitStatus(str, Enum):
    """Outcome of a fit, independent of any scientific inclusion threshold."""

    SUCCESS = "success"
    FAILED = "failed"


@dataclass(frozen=True, eq=False)
class SingleExpFitResult:
    """Single-exponential fit to one ACF or a stack of ACFs.

    The covariance follows the parameter order (amplitude, tau, offset).
    A failed fit retains the observation count and interval metadata, with
    NaN estimates and the failure reason in ``message``.
    """

    parameters: SingleExpParameters
    covariance: NDArray[np.float64]
    tau_ci: ConfidenceInterval
    r_squared: float
    explained_variance: float
    n_observations: int
    status: FitStatus
    message: str = ""

    def __post_init__(self) -> None:
        # Freezing the dataclass alone would leave the array mutable.
        covariance = np.array(self.covariance, dtype=np.float64, copy=True)
        covariance.setflags(write=False)
        object.__setattr__(self, "covariance", covariance)

    @property
    def tau(self) -> float:
        """Estimated timescale in lag steps."""
        return self.parameters.tau

    @property
    def success(self) -> bool:
        """Whether fitting succeeded, regardless of fit quality."""
        return self.status is FitStatus.SUCCESS
