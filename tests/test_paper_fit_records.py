import numpy as np

from isttc.tau import fit_single_exp, func_single_exp
from paper._shared.fit_records import single_exp_record


def test_paper_record_preserves_saved_fields_and_array_types():
    fit = fit_single_exp(func_single_exp(np.arange(30), 0.4, 5.0, 0.1))
    record = single_exp_record(fit)

    assert record.keys() == {
        "tau", "tau_lower", "tau_upper", "fit_r_squared",
        "explained_var", "popt", "pcov", "log_message",
    }
    assert record["log_message"] == "ok"
    assert record["tau"] == fit.tau
    assert record["tau_lower"] == fit.tau_ci.lower
    assert record["tau_upper"] == fit.tau_ci.upper
    assert record["fit_r_squared"] == fit.r_squared
    assert record["explained_var"] == fit.explained_variance
    assert isinstance(record["popt"], np.ndarray)
    np.testing.assert_array_equal(record["popt"], fit.parameters)
    np.testing.assert_array_equal(record["pcov"], fit.covariance)


def test_paper_record_preserves_scalar_nans_on_failure():
    record = single_exp_record(fit_single_exp(np.full(10, np.nan)))
    assert record.pop("log_message") == "ValueError"
    assert all(np.isscalar(value) and np.isnan(value) for value in record.values())
