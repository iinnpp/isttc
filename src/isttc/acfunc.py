# Re-export the ACF-facing API from internal module(s)

from ._core.autocorrelation import (
    acf_pearsonr_trial_avg,
    acf_sttc_trial_avg,
    acf_sttc_trial_concat,
    acf_sttc,
    acf_sttc_fast,
)

__all__ = [
    "acf_pearsonr_trial_avg",
    "acf_sttc_trial_avg",
    "acf_sttc_trial_concat",
    "acf_sttc",
    "acf_sttc_fast",
]
