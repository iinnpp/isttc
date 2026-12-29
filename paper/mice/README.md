# Allen mouse recordings

Start with the [research setup](../../config/README.md). For the published
snapshot, use the [v1.0.0 paper release](https://github.com/iinnpp/isttc/releases/tag/v1.0.0).

## Preparing the recordings

The [Allen loader](data_generation/load_dataset.ipynb) uses AllenSDK and the
cache in `mice.data`. It appends spontaneous activity and unit metadata to
`allen_func_conn_around30min_spont_with_quality_metrics.csv` in `allen_mice.results`.
Check for an existing file before rerunning the export.

Two settings matter when moving between notebooks and scripts.

- **Results directory.** The [mouse runner](analysis/run_allen_mice_data.py)
  looks for that CSV in `mice.results` when trimming recordings. The loader
  and resampling analysis use the independent `allen_mice.results` directory.
  Check which copy of the dataset you want to use.
- **Trial count.** The [trial generator](data_generation/generate_trials_dataset.ipynb)
  currently writes 200-trial dictionaries. The runner requests 100-trial
  dictionaries. Match `n_trials` to the files in `mice.results/cut_30min/`.

## Analyses and figures

| Question | Start here | Related files |
| --- | --- | --- |
| Which units were selected? | [Unit counts and firing rates](visualization/plot_dataset_info.ipynb) | The optional `regenerate` step appends selected units to `sua_list_constrained.csv`. |
| How stable are estimates across resamples? | [Estimate resampling parameters](analysis/estimate_resampling_params_mice.py) | [Compare iteration counts](analysis/resampling_params_estimate.ipynb) |
| How are the input measures calculated? | [Full-recording autocorrelations](analysis/calculate_and_plot_acf.ipynb) | [Local variation (Lv)](analysis/calculate_lv.ipynb) also reads synthetic Lv for comparison. |
| How do timescales vary across brain areas? | [Fit timescales by area](analysis/calculate_and_plot_tau_per_area.ipynb) | [Spread across trial samples](visualization/plot_tau_per_area_spread.ipynb) reads `area_taus_dict.json`. |
| How do four methods compare for single units? | [Single-unit estimates](analysis/calculate_and_plot_tau_per_unit_4methods.ipynb) uses `joypy` and exports two CSV tables for R. | [Fit quality and exclusions](visualization/plot_taus_inclusion.ipynb) |
| What changes with trial count? | [Single-unit trial-count analysis](analysis/calculate_and_plot_tau_per_unit_n_trials.ipynb) | [Inclusion by trial count](visualization/plot_taus_inclusion_n_trials.ipynb) |
| What changes with recording duration? | [Single-unit duration analysis](analysis/calculate_and_plot_tau_per_unit_signal_len.ipynb) | [Inclusion by recording duration](visualization/plot_taus_inclusion_var_duration.ipynb) |

The last two inclusion notebooks previously had the `-Copy1` suffix. Each reads the
corresponding single-unit table with missing values retained. The duration
files keep the original spelling `var_lenght` used by both Python and R.

## Statistical models

Run the R scripts from the repository root. The input paths below are relative
to `mice.results` or the optional `mice.statistics` directory.

| Analysis | CSV input |
| --- | --- |
| [Four-method comparison](statistics/mice_taus_units_4methods.R) | `cut_30min/tau_long_4_methods_df.csv` |
| [Trial methods by firing rate and Lv](statistics/mice_trial_methods_fr_lv.R) | `cut_30min/tau_long_2trial_methods_df.csv` |
| [Trial count](statistics/mice_taus_unit_n_trials_effect.R) | `tau_unit_long_2_methods_var_trials_df.csv` |
| [Recording duration](statistics/mice_taus_unit_duration_effect.R) | `tau_unit_long_2_methods_var_lenght_df.csv` |

## Archived for review

The exploratory notebooks vary [trial count](../../archive/mice/calculate_and_plot_tau_per_area_n_trials.ipynb)
and [recording duration](../../archive/mice/calculate_and_plot_tau_per_area_signal_len.ipynb)
at the **area** level. The [debugging notebook](../../archive/mice/test_bugs.ipynb)
inspects trial autocorrelations for one unit.

The earlier [five-method model](../../archive/mice/mice_taus_single_units.R)
and [effect-size analysis](../../archive/mice/mice_taus_single_units_dabestr_tests.R)
use separate resampling tables from `allen_mice`.
