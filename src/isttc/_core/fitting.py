"""Estimate intrinsic timescale (tau) from autocorrelation functions."""

import logging
import warnings
from typing import Callable, Literal, Optional

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from scipy.optimize import curve_fit, OptimizeWarning
from sklearn.metrics import explained_variance_score, r2_score

from .models import func_multi_exp, func_single_exp
from .results import (
    CandidateStatus,
    ConfidenceInterval,
    ExpComponent,
    ExpFitCandidate,
    FitData,
    FitStatus,
    MultiExpFitConfig,
    MultiExpFitResult,
    MultiExpParameters,
    SingleExpFitResult,
    SingleExpParameters,
)
from .validation import validate_boolean, validate_integer, validate_positive_real, validate_real

logger = logging.getLogger(__name__)

ExpModel = Callable[[np.ndarray, float, float, float], np.ndarray]
IntervalMethod = Literal["student_t", "normal"]

MAX_FIT_EVALUATIONS = 1_000_000_000
TAU_PARAM_INDEX = 1
CONFIDENCE_LEVEL = 0.95
BOUNDED_TAU_PARAMS = ([0, 0, -np.inf], [np.inf, np.inf, np.inf])


def _tau_interval(
    parameters: SingleExpParameters,
    covariance: np.ndarray,
    n_observations: int,
    method: IntervalMethod,
) -> ConfidenceInterval:
    quantile = (1 + CONFIDENCE_LEVEL) / 2
    if method == "student_t":
        dof = max(n_observations - len(parameters), 1)
        critical_value = stats.t.ppf(quantile, dof)
    else:
        critical_value = stats.norm.ppf(quantile)

    margin = critical_value * np.sqrt(covariance[TAU_PARAM_INDEX, TAU_PARAM_INDEX])
    return ConfidenceInterval(
        lower=float(parameters.tau - margin),
        upper=float(parameters.tau + margin),
        level=CONFIDENCE_LEVEL,
        method=method,
    )


def _fit_quality(y_true, y_pred):
    return r2_score(y_true, y_pred), explained_variance_score(y_true, y_pred)


def _multi_exp_initial_parameters(x, y, n_components, min_tau, max_tau, offset):
    """Construct initial component pairs and an additive baseline."""
    fractions = np.arange(1, n_components + 1, dtype=float) / (n_components + 1)
    fractions = np.clip(fractions + offset, 0.02, 0.98)
    log_taus = np.log(min_tau) + fractions * (np.log(max_tau) - np.log(min_tau))
    taus = np.exp(log_taus)

    # Jointly estimate starting amplitudes and the constant baseline for the
    # chosen taus, then project only the amplitudes onto their non-negative
    # parameter space. The baseline remains unbounded.
    design = np.column_stack([
        np.exp(-x[:, np.newaxis] / taus[np.newaxis, :]),
        np.ones(x.size),
    ])
    linear_params, *_ = np.linalg.lstsq(design, y, rcond=None)
    amplitudes = linear_params[:-1]
    baseline = linear_params[-1]
    scale = max(float(np.nanmax(np.abs(y))), np.finfo(float).eps)
    amplitudes = np.maximum(amplitudes, scale * 1e-6)

    initial = np.empty(2 * n_components + 1, dtype=float)
    initial[0:-1:2] = amplitudes
    initial[1:-1:2] = taus
    initial[-1] = baseline
    return initial


def _sort_multi_exp_fit(popt, pcov):
    """Order components by increasing tau and leave the baseline last."""
    component_order = np.argsort(popt[1:-1:2])
    parameter_order = [
        index
        for component in component_order
        for index in (2 * component, 2 * component + 1)
    ]
    parameter_order.append(len(popt) - 1)
    parameter_order = np.asarray(parameter_order)
    return popt[parameter_order], pcov[np.ix_(parameter_order, parameter_order)]


def _fit_multi_exp_candidate(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    n_components: int,
    config: MultiExpFitConfig,
    initialization_offsets: np.ndarray,
) -> ExpFitCandidate:
    """Keep the lowest-RSS attempt for this component count, then check eligibility."""
    n_params = 2 * n_components + 1
    if x_fit.size <= n_params:
        return ExpFitCandidate(
            n_components=n_components,
            status=CandidateStatus.INSUFFICIENT_OBSERVATIONS,
            message="insufficient observations",
        )

    lower_bounds = np.concatenate([
        np.tile([0.0, config.min_tau], n_components),
        [-np.inf],
    ])
    upper_bounds = np.concatenate([
        np.tile([np.inf, config.max_tau], n_components),
        [np.inf],
    ])
    best_attempt = None
    for offset in initialization_offsets:
        p0 = _multi_exp_initial_parameters(
            x_fit, y_fit, n_components, config.min_tau, config.max_tau, offset
        )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("error")
                popt, pcov = curve_fit(
                    func_multi_exp,
                    x_fit,
                    y_fit,
                    p0=p0,
                    bounds=(lower_bounds, upper_bounds),
                    maxfev=MAX_FIT_EVALUATIONS,
                )
            y_pred = func_multi_exp(x_fit, *popt)
            rss = float(np.sum((y_fit - y_pred) ** 2))
            if best_attempt is None or rss < best_attempt[0]:
                best_attempt = rss, popt, pcov
        except (RuntimeError, OptimizeWarning, RuntimeWarning, ValueError) as error:
            logger.debug(
                "Fit attempt for %d components failed with %s: %s",
                n_components, type(error).__name__, error,
            )
            continue

    if best_attempt is None:
        return ExpFitCandidate(
            n_components=n_components,
            status=CandidateStatus.FIT_FAILED,
            message="fit failed",
        )

    rss, popt, pcov = best_attempt
    popt, pcov = _sort_multi_exp_fit(popt, pcov)
    parameters = MultiExpParameters(
        components=tuple(
            ExpComponent(float(amplitude), float(tau))
            for amplitude, tau in zip(popt[:-1:2], popt[1:-1:2])
        ),
        baseline=float(popt[-1]),
    )
    eligible = np.all(parameters.component_fractions >= config.min_component_fraction)
    safe_rss = max(rss, np.finfo(float).tiny)
    bic = x_fit.size * np.log(safe_rss / x_fit.size) + n_params * np.log(x_fit.size)
    r_squared, explained_variance = _fit_quality(y_fit, parameters.predict(x_fit))
    return ExpFitCandidate(
        n_components=n_components,
        status=CandidateStatus.ELIGIBLE if eligible else CandidateStatus.BELOW_MIN_FRACTION,
        parameters=parameters,
        covariance=pcov,
        rss=rss,
        bic=float(bic),
        r_squared=float(r_squared),
        explained_variance=float(explained_variance),
        message="" if eligible else "component below minimum amplitude fraction",
    )


def fit_multi_exponential(
    acf: ArrayLike,
    *,
    lag_times: Optional[ArrayLike] = None,
    start_index: int = 1,
    max_components: int = 4,
    min_component_fraction: float = 0.01,
    min_tau: Optional[float] = None,
    max_tau: Optional[float] = None,
    n_initializations: int = 5,
    store_data: bool = True,
) -> MultiExpFitResult:
    """Fit and select 1--4 exponential components with an additive baseline.

    The fitted model is ``AC(t) = baseline + sum_i amplitude_i * exp(-t / tau_i)``.
    Including an additive baseline in every candidate makes the one-component
    model equivalent to ``func_single_exp`` up to parameterization. Candidate
    models are ranked by ``BIC = n * log(RSS / n) + k * log(n)``, where
    ``k = 2 * n_components + 1``. A candidate is eligible for selection only
    when every exponential component contributes at least
    ``min_component_fraction`` of the total exponential amplitude. The
    baseline is excluded from both this contribution calculation and the
    amplitude-weighted effective timescale. R-squared and explained variance
    are returned only as diagnostics.

    :param acf: 1D autocorrelation values.
    :param lag_times: Optional 1D lag values in physical units. If omitted,
        sample indices are used and returned taus are therefore in lag steps.
    :param start_index: Index of the first lag included in fitting.
    :param max_components: Maximum number of exponential components (1--4).
    :param min_component_fraction: Minimum fractional amplitude per component.
    :param min_tau: Optional lower timescale bound, in ``lag_times`` units.
    :param max_tau: Optional upper timescale bound, in ``lag_times`` units.
    :param n_initializations: Number of deterministic initializations per model.
    :param store_data: Retain the finite lag/ACF pairs used in fitting.
        With False, supply lag times explicitly to the result's predict method.
    :return: MultiExpFitResult with the resolved configuration, all candidates
        and the selected model, if any. Predictions are evaluated on demand.
    """
    ydata = np.asarray(acf, dtype=float)
    if ydata.ndim != 1:
        raise ValueError("acf must be one-dimensional")
    if lag_times is None:
        time_axis = np.arange(ydata.size, dtype=float)
    else:
        time_axis = np.asarray(lag_times, dtype=float)
        if time_axis.ndim != 1 or time_axis.shape != ydata.shape:
            raise ValueError("lag_times must be one-dimensional and match the ACF shape")
    start_index = validate_integer("start_index", start_index, minimum=0)
    if start_index >= ydata.size:
        raise ValueError("start_index must index an element of the ACF")
    max_components = validate_integer("max_components", max_components, minimum=1, maximum=4)
    validate_real("min_component_fraction", min_component_fraction)
    if not 0 <= min_component_fraction < 1:
        raise ValueError("min_component_fraction must be in [0, 1)")
    if min_tau is not None:
        validate_positive_real("min_tau", min_tau)
    if max_tau is not None:
        validate_positive_real("max_tau", max_tau)
    n_initializations = validate_integer("n_initializations", n_initializations, minimum=1)
    store_data = validate_boolean("store_data", store_data)

    x_fit = time_axis[start_index:]
    y_fit = ydata[start_index:]
    finite = np.isfinite(x_fit) & np.isfinite(y_fit)
    x_fit = x_fit[finite]
    y_fit = y_fit[finite]
    if x_fit.size < 3:
        raise ValueError("At least three finite ACF observations are required")
    if np.any(np.diff(x_fit) <= 0):
        raise ValueError("Fitted lag times must be strictly increasing")
    if np.any(x_fit < 0):
        raise ValueError("Fitted lag times must be non-negative")

    positive_steps = np.diff(np.unique(time_axis[np.isfinite(time_axis)]))
    positive_steps = positive_steps[positive_steps > 0]
    inferred_min_tau = float(np.min(positive_steps)) if positive_steps.size else np.nan
    resolved_min_tau = inferred_min_tau if min_tau is None else float(min_tau)
    resolved_max_tau = float(np.max(x_fit)) if max_tau is None else float(max_tau)
    if not np.isfinite(resolved_min_tau) or not np.isfinite(resolved_max_tau) or resolved_min_tau <= 0:
        raise ValueError("Timescale bounds must be finite and min_tau must be positive")
    if resolved_max_tau <= resolved_min_tau:
        raise ValueError("max_tau must be greater than min_tau")

    config = MultiExpFitConfig(
        start_index=start_index,
        max_components=max_components,
        min_component_fraction=min_component_fraction,
        min_tau=resolved_min_tau,
        max_tau=resolved_max_tau,
        n_initializations=n_initializations,
    )
    initialization_offsets = (
        np.asarray([0.0])
        if n_initializations == 1
        else np.linspace(-0.2, 0.2, n_initializations)
    )
    candidates = tuple(
        _fit_multi_exp_candidate(x_fit, y_fit, n_components, config, initialization_offsets)
        for n_components in range(1, max_components + 1)
    )
    selected = min(
        (candidate for candidate in candidates if candidate.eligible),
        key=lambda candidate: candidate.bic,
        default=None,
    )
    return MultiExpFitResult(
        config=config,
        candidates=candidates,
        selected=selected,
        n_observations=x_fit.size,
        data=FitData(lag_times=x_fit, acf=y_fit) if store_data else None,
    )


def _single_exp_lag_axis(lag_times: Optional[ArrayLike], n_lags: int) -> np.ndarray:
    """Build the full lag axis shared by all rows before excluding observations."""
    if lag_times is None:
        return np.arange(n_lags)

    times = np.asarray(lag_times, dtype=float)
    if times.shape != (n_lags,):
        raise ValueError("lag_times must be one-dimensional with one value per ACF lag")
    if not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("lag_times must be finite and non-negative")
    if np.any(np.diff(times) <= 0):
        raise ValueError("lag_times must be strictly increasing")
    return times


def _fit_single_exp(
    acfs: np.ndarray,
    model: ExpModel,
    *,
    lag_times: Optional[ArrayLike],
    start_index: int,
    ci_method: IntervalMethod,
    bounds: tuple[ArrayLike, ArrayLike],
) -> SingleExpFitResult:
    """Fit one curve or stacked rows using the caller's bounds and CI method."""
    n_lags = acfs.shape[-1]
    start_index = validate_integer("start_index", start_index, minimum=0)
    if start_index >= n_lags:
        raise ValueError("start_index must index an element of the ACF")
    time_axis = _single_exp_lag_axis(lag_times, n_lags)

    # Estimate one typical lag step before slicing or repeating the shared axis.
    p0 = None
    if lag_times is not None and n_lags > 1:
        initial_tau = float(np.median(np.diff(time_axis)))
        p0 = (1.0, initial_tau, 1.0)

    x = time_axis[start_index:]
    y = acfs[..., start_index:].ravel()
    if acfs.ndim == 2:
        x = np.tile(x, acfs.shape[0])

    n_observations = len(y)
    with warnings.catch_warnings():
        warnings.filterwarnings("error")
        try:
            popt, pcov = curve_fit(model, x, y, p0=p0, maxfev=MAX_FIT_EVALUATIONS, bounds=bounds)
            parameters = SingleExpParameters(*map(float, popt))
            tau_ci = _tau_interval(parameters, pcov, n_observations, ci_method)
            r_squared, explained_variance = _fit_quality(y, model(x, *popt))
        except (RuntimeError, OptimizeWarning, RuntimeWarning, ValueError) as error:
            logger.debug("Single-exponential fit failed with %s: %s", type(error).__name__, error)
            return SingleExpFitResult(
                parameters=SingleExpParameters(np.nan, np.nan, np.nan),
                covariance=np.full((3, 3), np.nan),
                tau_ci=ConfidenceInterval(np.nan, np.nan, CONFIDENCE_LEVEL, ci_method),
                r_squared=np.nan,
                explained_variance=np.nan,
                n_observations=n_observations,
                status=FitStatus.FAILED,
                message=type(error).__name__,
            )

    return SingleExpFitResult(
        parameters=parameters,
        covariance=pcov,
        tau_ci=tau_ci,
        r_squared=float(r_squared),
        explained_variance=float(explained_variance),
        n_observations=n_observations,
        status=FitStatus.SUCCESS,
    )


def fit_single_exp(
    acf: ArrayLike,
    *,
    lag_times: Optional[ArrayLike] = None,
    start_index: int = 1,
    model: ExpModel = func_single_exp,
) -> SingleExpFitResult:
    """Fit an exponential function to one ACF using non-linear least squares.

    The 95% confidence interval uses Student's t-distribution. The timescale
    and interval limits use the units of ``lag_times``, or lag steps if omitted.

    :param acf: 1D array, dependent data to fit
    :param lag_times: Optional 1D array of finite, non-negative, strictly
        increasing times, one per ACF value. The median spacing of the full
        axis supplies the initial tau, including for irregularly spaced lags.
    :param start_index: First included index. Skipping lags preserves their
        original time coordinates.
    :param model: Exponential model with parameters (amplitude, tau, offset).
    :return: SingleExpFitResult with one observation per included lag.
    """
    values = np.asarray(acf)
    if values.ndim != 1:
        raise ValueError("acf must be one-dimensional")
    return _fit_single_exp(
        values,
        model,
        lag_times=lag_times,
        start_index=start_index,
        ci_method="student_t",
        bounds=BOUNDED_TAU_PARAMS,
    )


def fit_single_exp_2d(
    acfs: np.ndarray,
    *,
    lag_times: Optional[ArrayLike] = None,
    start_index: int = 1,
    model: ExpModel = func_single_exp,
) -> SingleExpFitResult:
    """Fit an exponential function to stacked trial ACF values.

    The 95% confidence interval uses the normal distribution. The timescale
    and interval limits use the units of ``lag_times``, or lag steps if omitted.

    :param acfs: 2D array, one ACF per row with lags along columns
    :param lag_times: Optional 1D array of finite, non-negative, strictly
        increasing times shared by all rows, one per column. The median spacing
        of the full axis supplies the initial tau, including for irregular lags.
    :param start_index: First included column. Skipping lags preserves their
        original time coordinates.
    :param model: Exponential model with parameters (amplitude, tau, offset).
    :return: SingleExpFitResult counting the included observations across all rows.
    """
    values = np.asarray(acfs)
    if values.ndim != 2:
        raise ValueError("acfs must be two-dimensional")
    return _fit_single_exp(
        values,
        model,
        lag_times=lag_times,
        start_index=start_index,
        ci_method="normal",
        bounds=(-np.inf, np.inf),
    )
