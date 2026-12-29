# Synthetic data

Start with the [research setup](../../config/README.md). If you already have
the summary tables, go straight to [plotting timescales](visualization/plot_taus.ipynb).
For the published snapshot, use the [v1.0.0 paper release](https://github.com/iinnpp/isttc/releases/tag/v1.0.0).

## Data and analysis

| Task | Files | Inputs and outputs |
| --- | --- | --- |
| Simulate spike trains | [Generate spike trains](data_generation/generate_spike_trains.ipynb) | Writes Hawkes simulations with fixed or varying parameters to `synthetic.generated`. |
| Sample and bin trials | [Generate trial datasets](data_generation/generate_trials_dataset.ipynb) | Reads simulated trains from `synthetic.data` and creates trial dictionaries for different trial counts and bin sizes. |
| Assess resampling stability | [Run estimates](analysis/estimate_resampling_params_syn.py) and [compare iteration counts](analysis/resampling_params_estimate.ipynb) | Uses the separate `synthetic_data` input and results directories. |
| Measure local variation | [Calculate Lv](analysis/calculate_lv.ipynb) | Reads `spike_trains.pkl` and exports `lv_df.pkl` and `lv_df.csv`. |
| Compare runtimes | [Run selected methods](analysis/run_syn_data.py), then inspect [full signals](analysis/compute_time_full_signal.ipynb) or [trials](analysis/compute_time_trials.ipynb) | The runner currently selects two trial methods. Check its flags and output folder before changing the run. |
| Build summary tables | [Generate summaries](analysis/generate_summary_datasets.ipynb) | Combines previously fitted timescales with simulation parameters and Lv. Writes tables for all units and filtered subsets. |
| Assess zero padding | [Compare padding lengths](analysis/sttc_concat_zeros.ipynb) | Reads concatenated-trial results and exports `padding_df.csv` and `padding_df.pkl`. |

**Check filenames before running the generators.** The spike train generator
writes names such as `spike_trains_3params_var_len600sec_100000.pkl`. The trials
notebook expects a `1_` prefix for that input, while the Lv and summary notebooks
read `spike_trains.pkl`. Check which dataset each analysis needs before copying
or renaming files. Several notebooks have saving enabled.

## Figures

- [Simulation examples](visualization/data_gen_examples.ipynb) illustrate firing patterns, trial extraction and Lv.
- For example autocorrelation functions, compare [full signals](visualization/plot_acf_full.ipynb), [inclusion criteria](visualization/plot_acf_full_inclusion.ipynb) and [trials](visualization/plot_acf_trials.ipynb).
- For estimation error, see [timescale comparisons](visualization/plot_taus.ipynb), [bin and lag settings](visualization/plot_taus_n_lags.ipynb) and the [abcTau comparison](../abctau/visualization/plot_taus_with_abctau.ipynb).
- The [unit inclusion notebook](visualization/plot_taus_unit_inclusion.ipynb) also exports CSV files for statistical analysis. The companion notebooks vary [trial count](visualization/plot_taus_unit_inclusion_n_trials.ipynb) and [recording duration](visualization/plot_taus_unit_inclusion_var_duration.ipynb).

## Statistical models

Run R from the repository root. The scripts read from `synthetic.results` or
the optional `synthetic.statistics` directory.

| Question | R scripts | Notebook that exports the input tables |
| --- | --- | --- |
| How does bin size affect error? | [Full signals](statistics/syn_bin_size_effect.R) and [trials](statistics/syn_bin_size_effects_trials.R) | [Generate summaries](analysis/generate_summary_datasets.ipynb) |
| How does recording duration affect error? | [Duration model](statistics/syn_duration_effect_big_ds.R) | [Generate summaries](analysis/generate_summary_datasets.ipynb) |
| How does Lv vary with simulation parameters? | [Lv model](statistics/syn_lv.R) | [Calculate Lv](analysis/calculate_lv.ipynb) |
| How does error relate to fit quality? | [ACF decline, confidence intervals and R²](statistics/syn_parametric_inclusion_ree_vs_3params.R) | [Unit inclusion](visualization/plot_taus_unit_inclusion.ipynb) |
| How does runtime vary for full signals? | [Simulation parameters](statistics/syn_computation_time.R) and [duration](statistics/syn_computation_time_input_len.R) | [Full-signal timing](analysis/compute_time_full_signal.ipynb) |
| How does runtime vary for trials? | [Simulation parameters](statistics/syn_computation_time_trials.R) and [trial count](statistics/syn_computation_time_trials_input_len.R) | [Trial timing](analysis/compute_time_trials.ipynb) |

**Check the input filenames for these four models.** They expect files in
`param_fr_alpha_tau/` that the current notebooks do not export under these
names. Verify the table columns and filtering before using another export.

| Model | Expected CSV |
| --- | --- |
| [Full signals](statistics/syn_parametric_dataset.R) | `tau_plot_long_df.csv` |
| [Full signals with Lv](statistics/syn_parametric_dataset_lv.R) | `tau_plot_long_df_with_lv.csv` |
| [Trials](statistics/syn_parametric_dataset_trials.R) | `tau_trials_long_df.csv` |
| [Varying trial count](statistics/syn_parametric_dataset_trials_big_ds.R) | `tau_plot_long_trials_parametric_df.csv` |

## Archived for review

- The [methods notebook](../../archive/synthetic/methods_example.ipynb) loads six
  saved files from `synthetic.results/fixed_params/`. The [standalone examples](../../examples/)
  use the sample data shipped with the repository.
- Earlier fixed-parameter analyses cover [five methods](../../archive/synthetic/syn_5methods_fixed_param.R),
  [recording duration](../../archive/synthetic/syn_duration_effect.R) and
  [trial count](../../archive/synthetic/syn_n_trials_effect.R).
- Two alternative inclusion models use [R²](../../archive/synthetic/syn_parametric_inclusion.R)
  and [winsorized R²](../../archive/synthetic/syn_parametric_inclusion_full_rsquared.R)
  as outcomes.
