<img src="iSTTC_logo.png" align="left" width="320" alt="iSTTC logo" />

<h3> iSTTC: a robust method for accurate estimation of intrinsic neural timescales from single-unit recordings </h3>

Preprint on biorxiv ([here][isttc_biorxiv]).
Published in PLoS Computational Biology ([here][isttc_compbio]).

[isttc_biorxiv]:https://www.biorxiv.org/content/10.1101/2025.08.01.668071v1
[isttc_compbio]:https://doi.org/10.1371/journal.pcbi.1013385

The repository includes tools to compute iSTTC-based autocorrelation functions, fit timescales on continuous or epoched spiking data, and replicate analyses from the associated paper.
<br clear="left" />
### Installation

You can install the latest version of **isttc** directly from the GitHub repository:

```bash
pip install git+https://github.com/iinnpp/isttc.git
```
To install with optional plotting and notebook dependencies:

```bash
pip install "git+https://github.com/iinnpp/isttc.git#egg=isttc[plot,notebook]"
```

If you want to modify the code, clone the repository and install it in editable mode:

```bash
git clone https://github.com/iinnpp/isttc.git
cd isttc
pip install -e .
```

### Research configuration

The iSTTC library and the notebooks in [examples/](examples/) work without
research configuration. See [research setup](config/README.md) to configure the
shared YAML file for the Python notebooks and R scripts. Each dataset guide
links to the relevant analyses and statistical models.

The iSTTC paper guides cover [synthetic data](paper/synthetic/README.md),
[mouse recordings](paper/mice/README.md) and the [abcTau comparison](paper/abctau/README.md).
The [monkey fixation study](research/monkey/README.md) is a separate research project.

### How to run

Examples of how to use the iSTTC are in the Examples folder:

* generate_syn_data notebook contains code to generate test dataset (10 min long spike trains and sets of 40 x 1000 ms trails)
* estimate_tau notebook contains code to estimate intrinsic timescale using four methods: classic ACF and iSTTC on long spike trains and PearsonR and iSTTC on trials. Notebook generates plot of estimated intrinsic timescale and REE (relative estimation error).
* spike_trains.pkl, trials.pkl and trials_binned.pkl are sample datasets generated with generate_syn_data

The details of the method are explained in:
Pochinok, I., Hanganu-Opatz, I. L., & Chini, M. (2026). iSTTC: A robust method for accurate estimation of intrinsic neural timescales from single-unit recordings. PLoS Computational Biology, 22(3), e1013385. https://doi.org/10.1371/journal.pcbi.1013385

### Functions

#### Calling conventions and time units in v2

Pass the data as the first argument or by name. Give all settings by name,
including every argument of `simulate_hawkes_thinning`. The two exponential
model functions still accept positional parameters for curve fitting.

Use the same time unit for spike timestamps, durations, bin widths, lag shifts,
STTC windows and trial spacing within a call. No sampling frequency is inferred.
The simulator takes `firing_rate_hz`, `tau_ms` and `duration_ms` and returns
spike times in milliseconds. Use whole time steps for random trial sampling
and for lag shifts in the reference and concatenated STTC implementations.

For example, a 50 ms bin spans 1,500 samples at 30 kHz. Convert the bin
width once when working with sample indices.

```python
from isttc.spike_utils import bin_spike_train, bin_trials

spikes_ms = [10, 25, 70]
counts = bin_spike_train(spikes_ms, bin_width=50, duration=100)
trials = bin_trials([spikes_ms], bin_width=50, trial_duration=100)

sampling_rate_hz = 30_000
width_samples = int(50 * sampling_rate_hz / 1000)
counts_samples = bin_spike_train([300, 750, 2100], bin_width=width_samples, duration=3000)
```

Both spike trains yield counts of `[2, 1]`. Binning drops a partial final bin
and includes the right edge of the last complete bin. For trial-based STTC,
`trial_spacing` is the offset between consecutive trial starts.

#### Logging

Remove the `verbose` argument from calls to the ACF and spike train functions.
The library leaves logging configuration to the caller. To see diagnostic
summaries in a script or notebook, enable debug logging for `isttc`.

```python
import logging

logging.basicConfig()
logging.getLogger("isttc").setLevel(logging.DEBUG)
```

Use `logging.getLogger("isttc").setLevel(logging.WARNING)` to turn off
debug messages. Fit results still report failures through `fit.success`
and `fit.message` regardless of the logging level.

#### Autocorrelation results

`acf_sttc` and `acf_sttc_trial_concat` return one-dimensional NumPy arrays
with dtype `float64`. The fast implementation returns a `float32` array.
Each array starts at lag zero.

`acf_pearsonr_trial_avg` and `acf_sttc_trial_avg` return an
`isttc.acfunc.TrialACFResult` named tuple. Its `matrix` holds correlations
between time bins across trials. Its `average` holds the mean of each upper
diagonal, starting with the main diagonal and ignoring NaNs.

```python
import numpy as np
from isttc.acfunc import acf_pearsonr_trial_avg

counts = np.array([[0, 0, 2], [1, 1, 1], [2, 2, 0]])
result = acf_pearsonr_trial_avg(counts, n_lags=3)

result.matrix.shape  # (3, 3)
result.average       # array([1., 0., -1.])
matrix, average = result  # Unpacking still works.
```

#### Single-exponential fit results

`fit_single_exp` and `fit_single_exp_2d` return a frozen
`isttc.tau.SingleExpFitResult`. Use named fields in place of the old
seven-value tuple.

```python
import numpy as np
from isttc.tau import fit_single_exp, fit_single_exp_2d, func_single_exp

lags_s = np.arange(20) * 0.05
acf = func_single_exp(lags_s, 0.4, 0.2, 0.075)
fit = fit_single_exp(acf, lag_times=lags_s, start_index=1)

if fit.success:
    print(fit.tau, fit.tau_ci.lower, fit.tau_ci.upper)  # seconds
    print(fit.r_squared, fit.explained_variance)
    fitted_acf = func_single_exp(lags_s, *fit.parameters)
else:
    print(fit.status, fit.message)

acfs = np.stack([acf, acf + 0.01, acf - 0.01])
stacked_fit = fit_single_exp_2d(acfs, lag_times=lags_s)
```

- Supply one finite, non-negative, strictly increasing time per ACF value
  or column. The axis can be irregular and is shared by all rows of a stack.
  Supply the full axis even when skipping lags. For example, `start_index=1`
  above starts fitting at 0.05 seconds and preserves the time origin.
- Both fitters initialize tau to the median spacing of the full lag axis.
  For the example above, the starting estimate is 0.05 seconds, or 50 ms
  if you pass `lag_times=lags_s * 1000`. The fitted tau is 0.2 seconds or
  200 ms, respectively. Omitting `lag_times` keeps the default of one lag step.
- `fit.parameters` is a `SingleExpParameters` named tuple with `amplitude`,
  `tau` and `offset` in model order. The default model's additive baseline
  is `amplitude * offset`. For a custom model, use that model's own offset
  convention when reconstructing the curve. The read-only covariance matrix
  follows the same parameter order.
- `fit.tau` and the limits of `fit.tau_ci` use the units of `lag_times`.
  Omit `lag_times` to fit in lag steps. The
  `ConfidenceInterval` records the two-sided level (0.95) and method
  (`student_t` for one curve, `normal` for stacked curves).
  `fit.n_observations` counts all values from `start_index` onward across
  the fitted rows.
- `fit.success` means the fit completed. Apply any scientific quality
  criteria separately. On a handled fitting failure, `fit.status` is
  `FitStatus.FAILED` and the estimates, covariance and interval bounds are NaN.

#### Multi-exponential fit results

`fit_multi_exponential` returns a frozen `isttc.tau.MultiExpFitResult`.
It fits one candidate per component count and selects the eligible candidate
with the lowest Bayesian information criterion (BIC).

```python
import numpy as np
from isttc.tau import fit_multi_exponential

lags_ms = np.arange(0.0, 505.0, 5.0)
acf = 0.7 * np.exp(-lags_ms / 25) + 0.3 * np.exp(-lags_ms / 180) + 0.04
fit = fit_multi_exponential(acf, lag_times=lags_ms, max_components=2)

if fit.success:
    print(fit.tau_eff, fit.taus, fit.amplitudes, fit.baseline)
    print(fit.config.min_tau, fit.config.max_tau)
    fitted_acf = fit.predict()                 # At the observations used in fitting
    residuals = fit.residuals                  # fit.data.acf - fitted_acf
    smooth_curve = fit.predict(np.linspace(0, 500, 1000))

for candidate in fit.candidates:
    print(candidate.n_components, candidate.status, candidate.bic)
    if candidate.success:
        curve = candidate.predict(lags_ms)     # Also works for excluded models
```

- `fit.config` records the fitting settings, including the resolved tau
  bounds. All timescales use the units of `lag_times`, or lag steps if omitted.
- `fit.parameters.components` pairs each `amplitude` with its `tau`, ordered
  by increasing tau. The read-only covariance matrix follows
  `fit.parameters.as_tuple()` order, with the additive baseline last.
  `fit.component_fractions` and the amplitude-weighted mean `fit.tau_eff`
  exclude the baseline.
- `candidate.success` means optimization succeeded. A component below
  `min_component_fraction` makes the candidate ineligible for selection.
  `fit.selected` references the winning candidate. If none qualify,
  `fit.success` is false, `fit.selected` is `None` and `fit.tau_eff` is NaN.
  Inspect each candidate's `status` and `message` to see why.
- By default, `fit.data.lag_times` and `fit.data.acf` hold the finite pairs
  used after applying `start_index`. Predictions and residuals are computed
  on demand. With `store_data=False`, `fit.data` is `None` and residuals are
  unavailable. You can still call `fit.predict(lags_ms)` and inspect
  `fit.n_observations`.

#### `acf_sttc()`

Computes an **autocorrelation function (ACF)** for a spike train using the modified version of **Spike Time Tiling Coefficient (STTC)** ([Cutts and Eglen 2014][isttc]). This method quantifies temporal dependencies while remaining robust to firing rate variability and sparse spiking.  

[isttc]:https://pubmed.ncbi.nlm.nih.gov/25339742/

```python
def acf_sttc(spike_times, *, n_lags, lag_shift, sttc_dt, duration): ...
```
[go to implementation][acf_sttc]

[acf_sttc]:src/isttc/_core/autocorrelation.py#L312

#### `acf_sttc_fast()`

Uses `np.searchsorted` for spike-window matching and returns a float32 array.
For comparison with `acf_sttc()`, use integer lag shifts and keep the largest
shift below the recording duration. Fractional shifts and the endpoint can
produce different results in the two implementations.

```python
def acf_sttc_fast(spike_times, *, n_lags, lag_shift, sttc_dt, duration): ...
```

Benchmarking on 1000 synthetic Hawkes spike trains spanning firing rates from 0.01 to 10 Hz, timescales from 50 to 300 ms, and excitation strengths from 0.1 to 0.9 showed:

* average speedup across all 1000 spike trains: 17.69x
* median speedup across all 1000 spike trains: 12.73x
* average speedup for spike trains with at least 100 spikes: 27.64x
* median speedup for spike trains with at least 100 spikes: 27.80x

To reproduce the benchmark:

```bash
python benchmarks/benchmark_acf_sttc_fast.py --num-settings 1000 --repeats 1
```

[go to implementation][acf_sttc_fast]

[acf_sttc_fast]:src/isttc/_core/autocorrelation.py#L410

#### `acf_sttc_trial_concat()`

Computes the **autocorrelation function (ACF)** across multiple spike train trials using a modified **Spike Time Tiling Coefficient (STTC)**. Each trial is **zero-padded** before concatenation to prevent artificial correlations across trial boundaries. 

```python
def acf_sttc_trial_concat(
    trials, *, n_lags, lag_shift, sttc_dt, trial_duration, trial_spacing
): ...
```

[go to implementation][acf_sttc_trial_concat]

[acf_sttc_trial_concat]:src/isttc/_core/autocorrelation.py#L462
