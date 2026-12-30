# Changelog

All notable changes to iSTTC will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

Development towards version 2.0.0.

### Added

- `fit_single_exp` and `fit_single_exp_2d` accept optional `lag_times`,
  including irregular spacing. Tau and its confidence interval use the
  supplied time units. Both functions still default to lag steps.
- Fast iSTTC autocorrelation implementation (`acf_sttc_fast`) using
  vectorized spike-window matching with NumPy.
- Performance benchmarks comparing the reference and fast implementations.
- Multi-exponential fitting with Bayesian Information Criterion (BIC)
  model selection.
- Support for an additive baseline in multi-exponential models.
- Amplitude-weighted effective timescale estimation.
- Automated tests for autocorrelation computation, exponential fitting
  and agreement with the Elephant STTC implementation.
- Shared YAML configuration for research paths in Python and R.
- `isttc.acfunc.TrialACFResult` gives named access to `matrix` and `average`
  from both trial-averaged ACF estimators. Existing two-value unpacking works.

### Changed

- Spike trains accept one-dimensional lists, tuples and NumPy arrays of
  finite, non-decreasing integer or floating-point timestamps. Duplicate
  timestamps and empty trains are preserved. Trial collections must contain
  at least one train. Validation errors identify the affected trial by index.
  Recording and trial timestamps must be non-negative and may equal the
  supplied duration. `get_lv` allows any time origin.
- Scalar settings accept Python and NumPy scalars of the declared kind.
  Integer settings reject floats (including `20.0`) and booleans. Real
  settings accept finite integers and floats. Only booleans are valid for
  `store_data`. Invalid types raise `TypeError` and invalid values raise
  `ValueError`, with the argument name in the message.
- **Breaking API change.** Removed `verbose` from all five ACF estimators,
  `bin_spike_train`, `get_trials` and `get_lv`. Enable Python's `isttc` logger
  at `DEBUG` level for diagnostics, including summaries of undefined Pearson
  correlations and details of failed fits.
- **Breaking API change.** `fit_multi_exponential` returns a frozen
  `MultiExpFitResult` in place of a dictionary. Use `fit.amplitudes`,
  `fit.taus` and `fit.tau_eff` for the selected model. Inspect `fit.candidates`
  for individual results and `fit.config` for the resolved settings. Fitted
  observations are stored once by default. Pass `store_data=False` to omit
  them. Predictions and residuals are computed on demand.
- **Breaking API change.** `fit_single_exp` and `fit_single_exp_2d` return a
  frozen `SingleExpFitResult` in place of the seven-value tuple. Access the
  estimate with `fit.tau`, the interval with `fit.tau_ci` and the outcome
  with `fit.success`. Both fitters report the number of fitted observations,
  preserve their respective confidence interval methods and provide a
  read-only covariance matrix. Paper analyses retain their saved record format.
- `acf_sttc` and `acf_sttc_trial_concat` now return one-dimensional NumPy
  `float64` arrays. Call `.tolist()` if you need a Python list.
  `acf_sttc_fast` retains its `float32` output.
- Moved numerical implementations from `isttc.scripts` to `isttc._core`.
- **Breaking API change.** Removed trailing underscores from public parameter
  names and made settings keyword-only. The first data argument can still
  be positional. The simulator requires named arguments throughout. The two
  optimizer model functions keep their positional signatures.
- Renamed `bin_spike_train_fixed_len` to `bin_spike_train`. Supply `bin_width`
  and `duration` in the same time unit as the spikes. Convert milliseconds
  to samples in the caller when working with sample indices. Both binning
  functions now support fractional bin widths.
- Renamed the trial spacing argument to `trial_spacing` and the trial-average
  STTC bin width to `bin_width`. All ACF estimators use `n_lags`.
  The fitting functions use `start_index` and the single-exponential fits
  accept a custom `model`.
- Moved the research scripts out of the Python package into `paper/`,
  `research/monkey/` and `archive/abctau/`. The abcTau runner with a
  timeout is now `paper/abctau/analysis/run_abctau_with_timeout.py`.
- Organized synthetic notebooks by data generation, analysis and visualization
  under `paper/synthetic/`. The abcTau comparison plot moved to
  `paper/abctau/visualization/`.
- Organized mouse notebooks under `paper/mice/` and archived three exploratory
  notebooks in `archive/mice/`. Renamed the two `-Copy1` inclusion plots to
  distinguish trial count from recording duration.
- Moved the abcTau summary notebook to `paper/abctau/analysis/summarize_abctau_fits.ipynb`
  and kept five earlier experiments and diagnostics in `archive/abctau/`.
- Collected the separate monkey study in `research/monkey/`, including its
  analyses, draft notebooks, figures and R scripts.
- Grouped R analyses in `paper/synthetic/statistics/` and `paper/mice/statistics/`.
  Moved earlier models and the fixed-parameter methods notebook into the
  corresponding dataset folders under `archive/` for review.
- Standardized the single-exponential model parameterization.
- Updated documentation and publication references.
- Reorganized automated tests.

### Fixed

- Both single-exponential fitters now initialize tau from the median spacing
  of the supplied `lag_times`. A fixed starting value of 1 could cause a fit
  to fail or return a spurious timescale when using milliseconds or sample
  indices. Fits without `lag_times` are unchanged ([#7](https://github.com/iinnpp/isttc/issues/7)).
- Corrected the degrees of freedom used for confidence interval
  estimation by excluding omitted autocorrelation lags from the
  observation count.
- Added a baseline to multi-exponential fitting to reduce artifacts
  associated with slow components reaching the upper timescale bound.

### Removed

- The `isttc.scripts` package and its machine-specific `cfg_global.py`.
  Research scripts and notebooks now use the local `config/config.yaml`.
- Redundant single-exponential function (`func_single_exp_monkey`).
- Obsolete abcTau tutorial notebooks.
- Deprecated fitting functions and outdated tests.

### Scientific impact

- The default single-exponential model now uses
  `a * (exp(-x / tau) + c)` instead of `a * exp(-x / tau) + c`.
  This changes the interpretation of the offset parameter.
- Confidence intervals may differ from earlier versions due to
  the correction of degrees of freedom.

## [1.0.0] - iSTTC paper release

Original release accompanying the publication:

Pochinok, I., Hanganu-Opatz, I. L., & Chini, M. (2026).
iSTTC: A robust method for accurate estimation of intrinsic neural
timescales from single-unit recordings.
PLoS Computational Biology, 22(3), e1013385.

https://doi.org/10.1371/journal.pcbi.1013385

This release is preserved for reproducibility of the published analyses.

[1.0.0]: https://github.com/iinnpp/isttc/releases/tag/v1.0.0
