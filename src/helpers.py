import uuid
import yaml
import shutil
import numpy as np
import pandas as pd
import logging

from datetime import date, datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.log import get_handler

# Setup logging
handler = get_handler()
log = logging.getLogger(__name__)
log.handlers[:] = []
log.addHandler(handler)
log.setLevel(logging.DEBUG)


CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
CONFIG_YAML = CONFIG_DIR / "config.yaml"

with open(CONFIG_YAML, encoding="utf-8") as _f:
    CONFIG = yaml.safe_load(_f)


EXCLUDED_COLUMNS = list(CONFIG["excluded_columns"])
VALID_POSITIONS = list(CONFIG["valid_positions"])


def load_selected_columns(config) -> list:
    print(f"Loading selected features from: {config['selected_columns_path']}")
    features_data = pd.read_csv(config["selected_columns_path"])
    selected_columns = features_data["recommended_keep"].dropna().tolist()
    return selected_columns


SELECTED_COLUMNS = load_selected_columns(CONFIG)


def load_data(data_dir: str) -> pd.DataFrame:
    """
    Load all CSV files in the given folder and concatenate them into a single DataFrame.
    """
    all_files = sorted(Path(data_dir).glob("*.csv"))
    df_list = [pd.read_csv(f) for f in all_files]
    return pd.concat(df_list, ignore_index=True)


COACH_POSITIONS_DATA_PATH = "./data/helpers/coachplayers.csv"


def fix_coach_positions(
    data: pd.DataFrame, coach_pos_datapath: str = COACH_POSITIONS_DATA_PATH
) -> pd.DataFrame:
    coach_positions_data = pd.read_csv(coach_pos_datapath)

    mapping = dict(
        zip(coach_positions_data["full_name"], coach_positions_data["position"])
    )

    is_coach = data["position"] == "Coach"
    data.loc[is_coach, "position"] = data.loc[is_coach, "full_name"].map(mapping)

    return data


def compute_season_age(data: pd.DataFrame, month: int = 8, day: int = 1) -> pd.Series:
    """
    Age in whole years at the start of each season (default 1 August of the
    season's first year, e.g. 1 Aug 2021 for "2021/2022"), computed from
    `birthday_GMT`. The source `age` column is age at scrape time, not during
    the season.
    """
    birth = pd.to_datetime(data["birthday_GMT"], format="%Y/%m/%d")
    start_year = data["season"].str[:4].astype(int)
    had_birthday = (birth.dt.month < month) | (
        (birth.dt.month == month) & (birth.dt.day <= day)
    )
    return start_year - birth.dt.year - (~had_birthday).astype(int)


def unique_player_sample(
    df: pd.DataFrame, col_name: str, random_state: int = 42
) -> pd.DataFrame:
    """
    Return one randomly sampled row per unique value in col_name (e.g. one row
    per player), reproducible via random_state.
    """
    return df.groupby(col_name, group_keys=False).sample(n=1, random_state=random_state)


def features_to_list(explanation, max_display=10):
    """
    Return the feature names a SHAP plot shows individually (i.e. everything
    above the "Sum of N other features" row), ranked by mean |SHAP value|
    descending.
    """
    mean_abs = np.abs(explanation.values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:max_display]
    return [explanation.feature_names[i] for i in order]


def summarize_missing_and_zero(df):
    summary = pd.DataFrame(
        {
            "na_frac": df.isna().mean(),
            "zero_frac": (df == 0).mean(),
        }
    )
    summary["na_or_zero_frac"] = ((df.isna()) | (df == 0)).mean()
    summary = summary[summary["na_or_zero_frac"] > 0].sort_values(
        "na_or_zero_frac", ascending=False
    )

    return summary


def get_target_variable_assignment(
    season, current_club, ucl_labels_data, relegated_labels_data
):
    """
    Returns the target variable for a given season and current club.

    1    = UCL club
    -1   = Relegated
    0    = Everything else
    """
    # Ensure the year has a correct match with the season format in the labels data
    assert (
        season in ucl_labels_data["season"].values
        or season in relegated_labels_data["season"].values
    ), f"Season {season} not found in labels data."

    # Filter each labels table for the given season and current club
    is_ucl = not ucl_labels_data[
        (ucl_labels_data["season"] == season)
        & (ucl_labels_data["club"] == current_club)
    ].empty
    is_relegated = not relegated_labels_data[
        (relegated_labels_data["season"] == season)
        & (relegated_labels_data["club"] == current_club)
    ].empty

    if is_ucl:
        return 1
    elif is_relegated:
        return -1
    else:
        return 0


def drop_zero_labels(X, y):
    """
    Drop rows labelled 0 (neither UCL nor relegated) from X and y. Used by
    Study 02 (UCL vs. relegated). `y` may be a Series or a 1-column DataFrame;
    the original row index is kept.
    """
    if isinstance(y, pd.DataFrame):
        mask = y.iloc[:, 0] != 0
    else:
        mask = y != 0

    X_filtered = X.loc[mask].copy()
    y_filtered = y.loc[mask].copy()

    return X_filtered, y_filtered


def fix_labels(y, label_map: dict) -> pd.Series:
    """
    Map the raw labels (1 / 0 / -1) to a study's binary target with `label_map`,
    e.g. {1: 1, 0: 0, -1: 0} for Study 01 or {1: 1, -1: 0} for Study 02.
    `y` may be a Series or a 1-column DataFrame; returns a new Series.
    Raises ValueError if any label is missing from `label_map`.
    """
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]

    unmapped = set(y.unique()) - set(label_map)
    if unmapped:
        raise ValueError(
            f"Labels not in label_map {label_map}: {sorted(unmapped)} "
            f"({y.isin(unmapped).sum()} rows)"
        )

    return y.map(label_map)


def make_group_id(data: pd.DataFrame) -> pd.Series:
    """
    Club-season group ID, e.g. "Premier League_Arsenal_2021/2022". All players
    of one club in one season share it (and share the label `y`).
    """
    return data["league"] + "_" + data["Current Club"] + "_" + data["season"]


def club_season_train_test_split(
    data: pd.DataFrame, test_size: float = 0.25, random_state: int = 42
) -> pd.Series:
    """
    Assign whole club-season groups (`group_id`) to "train" or "test" and
    return the per-row assignment.

    The split is made on the group table, stratified by league x season x y,
    so every league-season keeps each outcome class in both sets. Run it once
    on all positions together so every position model uses the same groups.
    """
    groups = (
        data.groupby("group_id")
        .agg(
            league=("league", "first"),
            season=("season", "first"),
            y=("y", "first"),
            n_labels=("y", "nunique"),
        )
        .reset_index()
    )
    assert (groups["n_labels"] == 1).all(), "Label is not constant within a group."

    strata = groups["league"] + "_" + groups["season"] + "_" + groups["y"].astype(str)
    _, test_groups = train_test_split(
        groups["group_id"],
        test_size=test_size,
        random_state=random_state,
        stratify=strata,
    )
    is_test = data["group_id"].isin(set(test_groups))
    return is_test.map({True: "test", False: "train"})


def generate_hash_folder(base_dir: str = "./outputs") -> Path:
    """
    Create and return a fresh run folder at base_dir/<YYYY-MM-DD>/<8-char hash>.

    The dated parent folder is created automatically, so runs on a new day land
    under a new date folder.

    Example:
        run_dir = generate_hash_folder(base_dir="./outputs")
        # -> outputs/2026-09-03/a1b2c3d4
    """
    path = Path(base_dir) / date.today().isoformat() / uuid.uuid4().hex[:8]
    path.mkdir(parents=True, exist_ok=True)
    return path


def generate_run_folder(base_dir: str = "./outputs") -> Path:
    """
    Create a fresh run folder (via `generate_hash_folder`) and snapshot the whole
    `config/` folder into it as `<run>/config/`, so every run keeps a copy of the
    exact config it used.

    Example:
        run_dir = generate_run_folder(base_dir="./outputs")
        # -> outputs/2026-09-03/a1b2c3d4  (with config/ copied inside)
    """
    run_dir = generate_hash_folder(base_dir)
    shutil.copytree(CONFIG_DIR, run_dir / "config", dirs_exist_ok=True)
    log.info("Run folder created at %s (config snapshot included)", run_dir)
    return run_dir


def latest_run_dir(base_dir: str = "./outputs") -> Path:
    """
    Return the most recent run folder created by `generate_run_folder`
    (the one whose data/interim/ was written last).
    """
    interim_dirs = list(Path(base_dir).glob("*/*/data/interim"))
    if not interim_dirs:
        raise FileNotFoundError(f"No run folder in {base_dir}/; run Prepare_data.ipynb first.")
    return max(interim_dirs, key=lambda p: p.stat().st_mtime).parents[1]


def run_path(*parts) -> Path:
    """
    Join `parts` into a path and make sure its parent directory exists, so you
    can pass the result straight to `to_parquet` / `savefig` / etc.

        run_path(HASH_FOLDER, "data", "data.parquet")     # creates .../data/
        run_path(HASH_FOLDER, "plots", "shap", "gk.png")  # creates .../plots/shap/
    """
    path = Path(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_timestamp(timezone="America/New_York", format="%B %d, %Y %H:%M:%S %Z"):
    tz = ZoneInfo(timezone)
    timestamp = datetime.now(tz).strftime(format)
    return timestamp


def log_execution_timestamp(timezone="America/New_York"):
    timestamp = get_timestamp(timezone)
    print("\033[32m{}\033[0m".format(timestamp))


if __name__ == "__main__":
    print("Selected columns loaded:", SELECTED_COLUMNS)
    print("Generated hash folder:", generate_hash_folder())
