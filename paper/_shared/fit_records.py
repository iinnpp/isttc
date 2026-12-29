"""Convert single-exponential fits to the records used by the paper analyses."""

import numpy as np

from isttc.tau import SingleExpFitResult


def single_exp_record(fit: SingleExpFitResult) -> dict:
    """Keep the saved field names and scalar NaNs expected by the notebooks."""
    return {
        "tau": fit.tau,
        "tau_lower": fit.tau_ci.lower,
        "tau_upper": fit.tau_ci.upper,
        "fit_r_squared": fit.r_squared,
        "explained_var": fit.explained_variance,
        "popt": np.asarray(fit.parameters) if fit.success else np.nan,
        "pcov": fit.covariance.copy() if fit.success else np.nan,
        "log_message": "ok" if fit.success else fit.message,
    }
