# Monkey fixation study

This study examines single-unit and population timescales in PFdl and PFp.
It is independent of the iSTTC paper. References to “paper” and “Fig. 2” in
the original notebook text belong to this research.

## Before running the analyses

Follow the [research setup](../../config/README.md) and set `monkey.data`,
`monkey.results` and `monkey.figures` for this computer. Check these settings
in the files before running a sequence of notebooks.

- **Fixation window.** The [data loader](data_generation/load_monkey_data.py)
  currently bins existing 1,500 ms recordings. The main notebooks read
  1,000 ms files. Check the loader flags, `cut_interval` and filename suffixes.
- **Empty trials.** [Calculate ACFs](analysis/calculate_acf.ipynb) currently
  uses `empty_suffix = 'with'`. [Fit timescales](analysis/calculate_tau.ipynb)
  uses `'no'`. Match the suffix to the intended dataset in both notebooks.
- **Brain area.** Check `area` when generating files for `pfdl` and `pfp`.
  The comparisons use results from both areas.

## Analysis and statistics

| Task | Files and outputs |
| --- | --- |
| Flag units for inclusion | [Dataset constraints](analysis/calculate_dataset_constraints.ipynb) evaluates trial counts, firing rates and nonzero bins. |
| Compare single-unit fits | [Compare unit fits](analysis/compare_unit_fits.ipynb) combines ACFs and timescale estimates and exports `acf_tau_full_df.csv` and `acf_tau_full_df.pkl`. |
| Fit population timescales | [Population analysis](analysis/population_tau.ipynb) compares methods and unit-selection rules across PFdl and PFp. |
| Run statistical models | [Single-unit models](statistics/monkey_taus_single_unit.R) and [constrained dataset models](statistics/tau_constrained_dataset.R) read `fixation_period_1000ms_no_empty/acf_tau_full_df.csv`. Run R from the repository root. |

Both R scripts default to `monkey.results`. If you keep the exported table
elsewhere, check `monkey.statistics` for the single-unit models and
`monkey.constrained_statistics` for the constrained dataset.

## Visualizations and drafts

- Inspect [trial counts and dataset summaries](visualization/plot_dataset_info.ipynb),
  [spike rasters](visualization/plot_dataset_info_and_sua_raster.ipynb) and
  [ACF curves and heatmaps](visualization/plot_acf.ipynb).
- The [population snapshot](visualization/plot_population_tau_snapshot.ipynb)
  reads older results from `lab_meeting_snapshot/`. The
  [five-study comparison](visualization/plot_datasets_excluded_units_5papers.ipynb)
  summarizes unit inclusion in the literature.
- Two unfinished notebooks explore [ACF subsampling](analysis/todo_calculate_acf_parametric.ipynb)
  and [population timescales across trial subsets](analysis/todo_population_tau_subsampling.ipynb).
