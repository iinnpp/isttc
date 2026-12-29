# Research setup

Python and R read the same local `config/config.yaml`. The library and the
standalone examples do not read this file. For the published analysis snapshot,
use the [v1.0.0 paper release](https://github.com/iinnpp/isttc/releases/tag/v1.0.0).

## Set up each computer once

1. Copy [config.example.yaml](config.example.yaml) to `config.yaml` in this
   directory. Git ignores the local copy. Keep an existing local file if you
   already have one.
2. Set absolute paths for the datasets you use. Forward slashes work on Windows
   (`D:/data/mice`) and Unix (`/data/mice`). Data, results and figures can live
   on separate drives. Only the requested settings are validated.
3. Use the Python environment in [environment.yaml](../environment.yaml) and
   run `python -m pip install -e .` from the repository root. Existing research
   environments need PyYAML. For R, install the `yaml` package with
   `install.packages("yaml")` in addition to the packages used by each analysis.

The loaders do not create or check directories. Check the output locations
before running a script, especially if a drive is disconnected or a script
reuses existing filenames.

## Run from the repository root

For Python scripts, use module names so Python can find the repository's
`config` directory. For example, `python -m paper.mice.analysis.run_allen_mice_data`
runs the mouse analysis. To use file paths or start Jupyter with access to
`config` from nested notebooks, add the checkout to the current shell's
`PYTHONPATH` first. In PowerShell, run

```powershell
$env:PYTHONPATH = "$($PWD.Path);$env:PYTHONPATH"
jupyter lab
```

In Bash, use `PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" jupyter lab`.
For an IDE, add the repository root to the kernel's Python path.

Run R from the repository root as well. For example, use
`Rscript paper/synthetic/statistics/syn_lv.R` or open the repository as the working directory
in RStudio. These short checks print a path without reading the data.

```python
from config.load_config import get_path
print(get_path("synthetic", "results", "param_fr_alpha_tau", "lv_df.csv"))
```

```r
source("config/load_config.R")
print(get_path("synthetic", "results", "param_fr_alpha_tau", "lv_df.csv"))
```

## Directory conventions

| Section | What the paths point to |
| --- | --- |
| `synthetic` | `data` contains spike trains and trials. `generated` is the generator output. `results` contains analysis folders such as `param_fr_alpha_tau`. `trial_timing` holds trial runtime measurements. |
| `synthetic_data` | `data` contains the resampling input array. `results` contains the `resampling/` outputs. |
| `mice` | `data` is the Allen cache. `results` is the processed dataset directory containing `cut_30min/`. |
| `allen_mice` | The separate processed dataset used by Allen data preparation and resampling. |
| `monkey` | `data` contains the original fixation files. `results` contains processed recordings. |
| `abctau` | The runners read `synthetic.data`. Use separate folders for comparison results, timing runs, tests and archived fits. |

Figure scripts append their existing subdirectories to each `figures` path.
The R scripts read from `results` by default. If a copy of the tables lives on
another drive, set `statistics` in the relevant section to that directory.

### Optional paths for older copies

These settings are only needed when the same analysis used multiple drives
or snapshots. Omit them to use the main directories.

| Optional key | Default | Used by |
| --- | --- | --- |
| `synthetic.trial_timing_backup` | `trial_timing` | Trial timing notebook |
| `abctau.timing_backup` | `timing` | Initial abcTau timing table in that notebook |
| `synthetic.test_data`, `synthetic.test_results` | `data`, `results` | Earlier abcTau experiments |
| `synthetic.analysis_figures` | `figures` | Plots originally stored with analysis results |
| `monkey.draft_figures` | `figures` | [Monkey population snapshot](../research/monkey/visualization/plot_population_tau_snapshot.ipynb) |
| `monkey.constrained_statistics` | `results` | [Constrained monkey analysis](../research/monkey/statistics/tau_constrained_dataset.R) |
