# abcTau comparison

The comparison plots and the runtime plots use different sets of files.
See the [research setup](../../config/README.md) for local paths and the
[paper release](https://github.com/iinnpp/isttc/releases/tag/v1.0.0) for the published snapshot.

## Comparing timescale estimates

1. The [synthetic summary notebook](../synthetic/analysis/generate_summary_datasets.ipynb)
   writes `summary_tau_all_long_df_all_units.pkl` under
   `synthetic.results/param_fr_alpha_tau/`.
2. [Summarize abcTau fits](analysis/summarize_abctau_fits.ipynb) reads that
   table and four sets of saved fits from `abctau.results`. It estimates the
   posterior mode for each fit, joins the synthetic unit metadata and writes
   `summary_tau_all_long_df_all_units_abctau.pkl` beside the original table.
3. [Plot the comparison](visualization/plot_taus_with_abctau.ipynb) reads both
   tables. The five-method comparison uses `abctau_run2_dst_gamma`. Later
   cells compare the abcTau runs with each other.

The summary notebook expects a `final_results/` directory in each of
`all_abctau_run1_ou`, `all_abctau_run2_dst_gamma`,
`all_abctau_run3_dst_gamma` and `all_abctau_run4_dst_gamma`.
It reads the unit ID and final iteration from filenames such as
`spike_train_0_steps22.npy`.

## Measuring runtime

The [timeout runner](analysis/run_abctau_with_timeout.py) reads
`trials40_binned.pkl` from `synthetic.data` and attempts the first 1,000
entries with a 15-minute limit per unit. It writes to `abctau.timing`.
The [trial timing notebook](../synthetic/analysis/compute_time_trials.ipynb)
reads per-unit timing files from its `comp_time/` subdirectory. This run
does not populate the four comparison directories above.

## Archived notebooks

| Notebook | What it examines |
| --- | --- |
| [Continuous signals](../../archive/abctau/syn_dataset.ipynb) | An adapted tutorial using the `oneTauOU` model. |
| [Single trial-dataset entry](../../archive/abctau/syn_dataset_trials.ipynb) | Fits one entry and writes to `test_timeout/`. |
| [ACF diagnostics](../../archive/abctau/syn_dataset_trials_summ_stat.ipynb) | Compares summary statistics and exports `acf_comp/elapsed_time_df.csv`. |
| [Individual fit](../../archive/abctau/syn_dataset_trials_visualize_results.ipynb) | Inspects a saved posterior from the fourth run. |
| [Trial summaries and iSTTC](../../archive/abctau/syn_dataset_trials_with_isttc.ipynb) | Compares trial summaries and passes the abcTau `comp_cc` statistic to the fit. |
