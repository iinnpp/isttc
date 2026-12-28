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
