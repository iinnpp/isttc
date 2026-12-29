"""Exponential models, timescale estimation and fit results."""

from ._core.fitting import (
    fit_multi_exponential,
    fit_single_exp,
    fit_single_exp_2d,
    func_multi_exp,
    func_single_exp,
)
from ._core.results import (
    ConfidenceInterval,
    FitStatus,
    SingleExpFitResult,
    SingleExpParameters,
)

__all__ = [
    "ConfidenceInterval",
    "FitStatus",
    "SingleExpFitResult",
    "SingleExpParameters",
    "fit_multi_exponential",
    "fit_single_exp",
    "fit_single_exp_2d",
    "func_multi_exp",
    "func_single_exp",
]
