import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from isttc import acfunc, spike_utils, tau


def test_plain_import_exposes_public_modules():
    # Other tests import submodules during collection, masking missing root imports.
    check = """
import isttc

assert set(isttc.__all__) == {"acfunc", "tau", "spike_utils"}
for name in isttc.__all__:
    assert getattr(isttc, name).__name__ == f"isttc.{name}"
"""
    subprocess.run(
        [sys.executable, "-E", "-B", "-c", check],
        cwd=Path(__file__).resolve().parents[1] / "src",
        check=True,
    )


@pytest.mark.parametrize(
    ("function", "data", "options"),
    [
        (acfunc.acf_sttc, "spike_times", "n_lags lag_shift sttc_dt duration verbose"),
        (acfunc.acf_sttc_fast, "spike_times", "n_lags lag_shift sttc_dt duration verbose"),
        (acfunc.acf_pearsonr_trial_avg, "binned_trials", "n_lags verbose"),
        (acfunc.acf_sttc_trial_avg, "trials", "n_lags bin_width sttc_dt trial_spacing verbose"),
        (
            acfunc.acf_sttc_trial_concat,
            "trials",
            "n_lags lag_shift sttc_dt trial_duration trial_spacing verbose",
        ),
        (tau.fit_single_exp, "acf", "lag_times start_index model"),
        (tau.fit_single_exp_2d, "acfs", "lag_times start_index model"),
        (
            tau.fit_multi_exponential,
            "acf",
            "lag_times start_index max_components min_component_fraction "
            "min_tau max_tau n_initializations store_data",
        ),
        (spike_utils.simulate_hawkes_thinning, None, "firing_rate_hz tau_ms alpha duration_ms seed"),
        (spike_utils.bin_spike_train, "spike_times", "bin_width duration verbose"),
        (spike_utils.get_trials, "spike_times", "duration n_trials trial_duration verbose"),
        (spike_utils.bin_trials, "trials", "bin_width trial_duration"),
        (spike_utils.get_lv, "spike_times", "verbose"),
    ],
)
def test_public_parameters(function, data, options):
    parameters = dict(inspect.signature(function).parameters)
    assert all(p.annotation is not inspect.Parameter.empty for p in parameters.values())
    if data is not None:
        assert parameters.pop(data).kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert set(parameters) == set(options.split())
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())
