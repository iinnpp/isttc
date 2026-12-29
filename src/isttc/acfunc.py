"""Autocorrelation estimators and their result types."""

from ._core.autocorrelation import (
    acf_pearsonr_trial_avg,
    acf_sttc_trial_avg,
    acf_sttc_trial_concat,
    acf_sttc,
    acf_sttc_fast,
)
from ._core.results import TrialACFResult

__all__ = [
    "TrialACFResult",
    "acf_pearsonr_trial_avg",
    "acf_sttc_trial_avg",
    "acf_sttc_trial_concat",
    "acf_sttc",
    "acf_sttc_fast",
]
