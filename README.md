# Football club level classification

Position-specific machine-learning classifiers that predict whether a footballer's club plays in the **UEFA Champions League (UCL)** in a given season, from that player's season statistics. Separate models are trained for goalkeepers, defenders, midfielders and forwards.

- **Study 1:** players at UCL clubs vs. players at all other clubs (non-UCL).
- **Study 2:** players at UCL clubs vs. players at relegated clubs.

The sample covers the Premier League, La Liga and Serie A from 2021/22 to 2025/26 (players with at least 900 minutes in a season; 5,089 player-seasons, 300 club-seasons, 68 features). The train/test split is made by club-season (225 train / 75 test), so all players of one club in one season are on the same side. Six models are compared and tuned with grouped cross-validation and randomized search. The tuned random forest is evaluated on the test set, and SHAP is used to show which features drive its predictions.

## Data

The player data come from [FootyStats](https://footystats.org/) and are **not distributed** with this repository (`data/` is git-ignored). The two club label lists are included in `labels/` (`labels/ucl_clubs.csv`, `labels/relegated_clubs.csv`); copy them to `data/labels/` before running. UCL clubs are taken from UEFA, relegated clubs from the official league tables (Premier League, Lega Serie A) and from ESPN for LaLiga. The FootyStats exports, the feature list and the helper files are not distributed. To run the code, place these files under `data/`:

| Path | Role |
|---|---|
| `data/*.csv` | FootyStats season player exports, one file per league-season (15 files, e.g. `england-premier-league-players-2021-to-2022-stats.csv`, `spain-la-liga-players-...`, `italy-serie-a-players-...`). All CSVs directly in `data/` are loaded and concatenated in file-name order. |
| `data/labels/ucl_clubs.csv` | UCL clubs per season (columns `season`, `club`). Gives the positive class. Copy from `labels/`. |
| `data/labels/relegated_clubs.csv` | Relegated clubs per season (columns `season`, `club`, `league`). Gives the Study 2 comparison group. Copy from `labels/`. |
| `data/features/selected_features_2026-09-02.csv` | Candidate feature list; its `recommended_keep` column is the set of columns kept before modelling. The path is set in `config/config.yaml` (`selected_columns_path`). |
| `data/helpers/coachplayers.csv` | Playing position (`full_name`, `position`, `season`) for players listed with position "Coach" in the exports. |
| `data/helpers/columns_description.csv` | Display labels (`column`, `description`) for features in the SHAP plots. |

Club names in the label files must match the exports' `Current Club` values exactly. Players at a UCL club are labelled 1, at a relegated club -1 and at any other club 0; each study maps these to a binary target. `config/config.yaml` lists the columns excluded from the features (identifiers, leakage and redundant columns) and the valid positions.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (Python 3.13 is installed by uv if needed):

```bash
uv sync
```

## Running

Run everything from the repository root, in this order:

1. **`Prepare_data.ipynb`**: loads and cleans the data, assigns the labels, makes the club-season train/test split and writes a new run folder `outputs/<date>/<hash>/` (config snapshot, `data/data.parquet`, split table and per-position splits in `data/interim/`).
2. **`Study_01.ipynb`**, then **`Study_02.ipynb`**: cross-validation of six models, randomized-search tuning (100 iterations, grouped CV), test-set confusion matrices of the tuned random forest, default vs. tuned comparison and SHAP. The notebooks use the most recent run folder and write their results into it (`results/study_0N/`, SHAP rankings).
3. The scripts, which also default to the most recent run folder (pass a run folder path as an argument to use another one):

   ```bash
   uv run python -m scripts.data_characteristics       # descriptive statistics of the sample
   uv run python -m scripts.confusion_matrix_figures   # Figures 2-3 and confusion-matrix metrics
   uv run python -m scripts.shap_tuned_figures         # Figures 4-5 and SHAP top-10 tables
   ```

   `shap_tuned_figures` re-tunes the random forests and checks that the hyperparameters and top-10 features match the Study notebooks' output before writing anything.

   Both figure scripts render at 100 dpi by default. Add `--dpi 600` for the print-resolution figures used in the paper; these are written next to the 100-dpi files with a `_600dpi` suffix.

All random seeds are fixed (`random_state=42`). The whole pipeline takes about 15 minutes on a laptop, most of it in tuning.

## Results

`results/` holds the final results (aggregates only, no player-level data):

| Path | Contents |
|---|---|
| `results/study_0N/cv_full_data_<position>.csv` | 5-fold grouped CV of the six default models on the full position data (mean ± SD) |
| `results/study_0N/cv_train_default_vs_tuned_<position>.csv` | Grouped CV on the training data, default vs. tuned models |
| `results/study_0N/hyperparameters_tuned_rf.csv` | Tuned random forest hyperparameters per position |
| `results/confusion_matrices.csv` | Test confusion matrices of the tuned random forest (TN, FP, FN, TP) with recall, specificity, balanced accuracy and precision |
| `results/figures/figure_2_confusion_matrices.png`, `figure_3_confusion_matrices.png` | Test confusion matrices, Study 1 and Study 2 |
| `results/figures/figure_4_tuned.png`, `figure_5_tuned.png` | SHAP summary plots (top 10 features) of the tuned random forest, Study 1 and Study 2 |
| `results/figures/top10_features_tuned_study_0N.csv` | Top 10 SHAP features per position, with mean \|SHAP\| and the Spearman correlation between feature value and SHAP value (> 0: higher values favour UCL) |
| `results/data_characteristics/table_data_characteristics.csv` | Descriptive statistics of the sample |

A run of the pipeline writes the same files, at the same relative paths, into its run folder. The figure PNGs here are the 600-dpi renders (`--dpi 600`, written by a run as `*_600dpi.png`).

## Code

- `src/helpers.py`: config, data loading, labelling, club-season split, run folders
- `src/eval.py`: model set, cross-validation, tuning, evaluation tables and plots
- `src/models.py`: hyperparameter search spaces
- `src/explanations.py`: SHAP explanations and plots
- `src/log.py`, `src/display.py`: logging and DataFrame display helpers
