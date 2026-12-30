"""Result types exposed by the public iSTTC modules."""

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .models import func_multi_exp


def _readonly_array(values: ArrayLike) -> NDArray[np.float64]:
    """Keep a private copy so callers can still change their inputs."""
    array = np.array(values, dtype=np.float64, copy=True)
    array.setflags(write=False)
    return array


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
    """Whether a single fit succeeded or multi-exponential selection found a model."""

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
        object.__setattr__(self, "covariance", _readonly_array(self.covariance))

    def __setstate__(self, state: dict) -> None:
        # Unpickling skips __post_init__ and protocol 4 can restore writable arrays.
        self.__dict__.update(state)
        self.covariance.setflags(write=False)

    @property
    def tau(self) -> float:
        """Timescale in the supplied lag units, or lag steps if times were omitted."""
        return self.parameters.tau

    @property
    def success(self) -> bool:
        """Whether fitting succeeded, regardless of fit quality."""
        return self.status is FitStatus.SUCCESS


@dataclass(frozen=True, eq=False)
class FitData:
    """Read-only copies of the finite pairs retained after applying the start index."""

    lag_times: NDArray[np.float64]
    acf: NDArray[np.float64]

    def __post_init__(self) -> None:
        object.__setattr__(self, "lag_times", _readonly_array(self.lag_times))
        object.__setattr__(self, "acf", _readonly_array(self.acf))

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.lag_times.setflags(write=False)
        self.acf.setflags(write=False)


@dataclass(frozen=True)
class MultiExpFitConfig:
    """Settings used for every candidate, including the resolved tau bounds."""

    start_index: int
    max_components: int
    min_component_fraction: float
    min_tau: float
    max_tau: float
    n_initializations: int


class ExpComponent(NamedTuple):
    """One exponential decay, with tau in the same units as the lag times."""

    amplitude: float
    tau: float


@dataclass(frozen=True)
class MultiExpParameters:
    """Exponential components in increasing tau order and an additive baseline."""

    components: tuple[ExpComponent, ...]
    baseline: float

    @property
    def n_components(self) -> int:
        return len(self.components)

    @property
    def amplitudes(self) -> NDArray[np.float64]:
        return _readonly_array([component.amplitude for component in self.components])

    @property
    def taus(self) -> NDArray[np.float64]:
        return _readonly_array([component.tau for component in self.components])

    @property
    def component_fractions(self) -> NDArray[np.float64]:
        """Fraction of the total exponential amplitude in each component."""
        amplitudes = self.amplitudes
        total = amplitudes.sum()
        fractions = amplitudes / total if total > 0 else np.zeros_like(amplitudes)
        fractions.setflags(write=False)
        return fractions

    @property
    def tau_eff(self) -> float:
        """Amplitude-weighted mean tau, undefined for zero total amplitude."""
        amplitudes = self.amplitudes
        total = amplitudes.sum()
        return float(np.sum(amplitudes * self.taus) / total) if total > 0 else np.nan

    def as_tuple(self) -> tuple[float, ...]:
        """Flatten the pairs in optimizer and covariance order, baseline last."""
        return tuple(value for pair in self.components for value in pair) + (self.baseline,)

    def predict(self, lag_times: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the full model including the baseline."""
        return func_multi_exp(lag_times, *self.as_tuple())


class CandidateStatus(str, Enum):
    """Outcome for a particular component count before BIC selection."""

    ELIGIBLE = "eligible"
    BELOW_MIN_FRACTION = "below_min_fraction"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    FIT_FAILED = "fit_failed"


@dataclass(frozen=True, eq=False)
class ExpFitCandidate:
    """Best optimization attempt for a given number of exponential components.

    Successful fits retain their parameters and diagnostics even when a small
    component excludes them from selection. Failed or skipped candidates have
    no parameters or covariance and report NaN diagnostics.
    """

    n_components: int
    status: CandidateStatus
    parameters: Optional[MultiExpParameters] = None
    covariance: Optional[NDArray[np.float64]] = field(default=None, repr=False)
    rss: float = np.nan
    bic: float = np.nan
    r_squared: float = np.nan
    explained_variance: float = np.nan
    message: str = ""

    def __post_init__(self) -> None:
        if self.covariance is not None:
            object.__setattr__(self, "covariance", _readonly_array(self.covariance))

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if self.covariance is not None:
            self.covariance.setflags(write=False)

    @property
    def n_parameters(self) -> int:
        """Two parameters per component and one shared baseline."""
        return 2 * self.n_components + 1

    @property
    def success(self) -> bool:
        """Whether optimization succeeded, including fits excluded from selection."""
        return self.status in (CandidateStatus.ELIGIBLE, CandidateStatus.BELOW_MIN_FRACTION)

    @property
    def eligible(self) -> bool:
        """Whether this candidate can compete for the lowest BIC."""
        return self.status is CandidateStatus.ELIGIBLE

    @property
    def amplitudes(self) -> NDArray[np.float64]:
        return self.parameters.amplitudes if self.parameters is not None else _readonly_array([])

    @property
    def taus(self) -> NDArray[np.float64]:
        return self.parameters.taus if self.parameters is not None else _readonly_array([])

    @property
    def component_fractions(self) -> NDArray[np.float64]:
        if self.parameters is None:
            return _readonly_array([])
        return self.parameters.component_fractions

    @property
    def baseline(self) -> float:
        return self.parameters.baseline if self.parameters is not None else np.nan

    @property
    def tau_eff(self) -> float:
        return self.parameters.tau_eff if self.parameters is not None else np.nan

    def predict(self, lag_times: ArrayLike) -> NDArray[np.float64]:
        """Predict at explicit lags for any successfully fitted candidate."""
        if self.parameters is None:
            raise RuntimeError(f"Cannot predict for this candidate: {self.status.value}")
        return self.parameters.predict(lag_times)


@dataclass(frozen=True, eq=False)
class MultiExpFitResult:
    """Model selection for one ACF, with candidates ordered by component count.

    The selected candidate has the lowest BIC among eligible models. Its
    estimates and diagnostics are available directly on the result. If no
    candidate qualifies, the result has zero components and NaN scalar estimates.
    """

    config: MultiExpFitConfig
    candidates: tuple[ExpFitCandidate, ...]
    selected: Optional[ExpFitCandidate]
    n_observations: int
    data: Optional[FitData] = field(default=None, repr=False)

    @property
    def success(self) -> bool:
        """Whether at least one candidate qualified for selection."""
        return self.selected is not None

    @property
    def status(self) -> FitStatus:
        return FitStatus.SUCCESS if self.success else FitStatus.FAILED

    @property
    def message(self) -> str:
        return "" if self.success else "no eligible model"

    @property
    def n_components(self) -> int:
        return self.selected.n_components if self.selected is not None else 0

    @property
    def parameters(self) -> Optional[MultiExpParameters]:
        return self.selected.parameters if self.selected is not None else None

    @property
    def covariance(self) -> Optional[NDArray[np.float64]]:
        return self.selected.covariance if self.selected is not None else None

    @property
    def amplitudes(self) -> NDArray[np.float64]:
        return self.selected.amplitudes if self.selected is not None else _readonly_array([])

    @property
    def taus(self) -> NDArray[np.float64]:
        return self.selected.taus if self.selected is not None else _readonly_array([])

    @property
    def component_fractions(self) -> NDArray[np.float64]:
        if self.selected is None:
            return _readonly_array([])
        return self.selected.component_fractions

    @property
    def baseline(self) -> float:
        return self.selected.baseline if self.selected is not None else np.nan

    @property
    def tau_eff(self) -> float:
        return self.selected.tau_eff if self.selected is not None else np.nan

    @property
    def rss(self) -> float:
        return self.selected.rss if self.selected is not None else np.nan

    @property
    def bic(self) -> float:
        return self.selected.bic if self.selected is not None else np.nan

    @property
    def r_squared(self) -> float:
        return self.selected.r_squared if self.selected is not None else np.nan

    @property
    def explained_variance(self) -> float:
        return self.selected.explained_variance if self.selected is not None else np.nan

    def predict(self, lag_times: Optional[ArrayLike] = None) -> NDArray[np.float64]:
        """Evaluate the selected model at the stored lags or a supplied 1D grid."""
        if self.selected is None:
            raise RuntimeError("Cannot predict without a selected model")
        if lag_times is None:
            if self.data is None:
                raise ValueError("Supply lag_times when fitting with store_data=False")
            lag_times = self.data.lag_times
        return self.selected.predict(lag_times)

    @property
    def residuals(self) -> NDArray[np.float64]:
        """Observed ACF minus the selected model at the fitted lags."""
        if self.data is None:
            raise RuntimeError("Residuals require fitting with store_data=True")
        return self.data.acf - self.predict()
