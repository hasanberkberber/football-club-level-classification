"""
Descriptive statistics of the analysed sample (data characteristics table).

Run from the repo root after Prepare_data.ipynb (defaults to the most recent run
folder in outputs/):

    uv run python -m scripts.data_characteristics [RUN_DIR]

Reads `<RUN_DIR>/data/data.parquet` and writes `table_data_characteristics.csv`,
`data_characteristics.md` and `facts.json` to `<RUN_DIR>/data_characteristics/`.

One row of the data is a player-club-season. A player is identified by
(name, birthday), since names are not unique.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # repo root, so `import src` works when run by path

import pandas as pd  # noqa: E402

from src.helpers import latest_run_dir  # noqa: E402

RUN_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run_dir()
OUT_DIR = RUN_DIR / "data_characteristics"

POSITION_ORDER = ["Goalkeeper", "Defender", "Midfielder", "Forward"]
LEAGUE_ORDER = ["Premier League", "La Liga", "Serie A"]
DOMESTIC_NATIONALITY = {"Premier League": "England", "La Liga": "Spain", "Serie A": "Italy"}


def mean_sd(s: pd.Series, digits: int = 1) -> str:
    return f"{s.mean():,.{digits}f} ± {s.std():,.{digits}f}"


def median_iqr(s: pd.Series, digits: int = 0) -> str:
    q1, q2, q3 = s.quantile([0.25, 0.5, 0.75])
    return f"{q2:,.{digits}f} [{q1:,.{digits}f}–{q3:,.{digits}f}]"


def n_pct(n: int, total: int) -> str:
    return f"{n:,} ({100 * n / total:.1f}%)"


def build_table(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Rows of (section, characteristic, value)."""
    n = len(df)
    seasons_per_player = df.groupby("player_id")["season"].nunique()
    rows = []

    def add(section, label, value):
        rows.append((section, label, value))

    s = "Sample"
    add(s, "Leagues", ", ".join(LEAGUE_ORDER))
    add(s, "Seasons", f"{df['season'].min()} to {df['season'].max()} ({df['season'].nunique()})")
    add(s, "Player-seasons, n", f"{n:,}")
    add(s, "Unique players, n", f"{df['player_id'].nunique():,}")
    add(s, "Seasons per player, mean ± SD", mean_sd(seasons_per_player, 2))
    add(s, "Clubs, n", f"{df['Current Club'].nunique()}")
    add(s, "Club-seasons, n", f"{df['club_season'].nunique()}")

    s = "Age and playing time"
    add(s, "Age at season start (y), mean ± SD", mean_sd(df["age"]))
    add(s, "Age at season start (y), range", f"{df['age'].min()}–{df['age'].max()}")
    add(s, "Minutes played, mean ± SD", mean_sd(df["minutes_played_overall"], 0))
    add(s, "Minutes played, median [IQR]", median_iqr(df["minutes_played_overall"]))
    add(s, "Appearances, mean ± SD", mean_sd(df["appearances_overall"]))
    add(s, "Games started, mean ± SD", mean_sd(df["games_started"]))

    s = "Position, n (%)"
    for pos in POSITION_ORDER:
        add(s, pos, n_pct((df["position"] == pos).sum(), n))

    s = "League, n (%)"
    for lg in LEAGUE_ORDER:
        add(s, lg, n_pct((df["league"] == lg).sum(), n))

    s = "Season, n (%)"
    for season in sorted(df["season"].unique()):
        add(s, season, n_pct((df["season"] == season).sum(), n))

    # Club status is assigned per club-season: UCL (y = 1), other (0), relegated (-1).
    club_statuses = {"UCL club": 1, "Other club": 0, "Relegated club": -1}

    s = "Player-seasons by club status, n (%)"
    for label, y in club_statuses.items():
        add(s, label, n_pct((df["y"] == y).sum(), n))

    s = "Club-seasons by club status, n (%)"
    n_club_seasons = df["club_season"].nunique()
    for label, y in club_statuses.items():
        add(s, label, n_pct(df.loc[df["y"] == y, "club_season"].nunique(), n_club_seasons))

    s = "Nationality"
    add(s, "Nationalities, n", f"{df['nationality'].nunique()}")
    domestic = df["nationality"] == df["league"].map(DOMESTIC_NATIONALITY)
    # Domestic status depends on the league played in, so it is counted per player-season.
    add(s, "Domestic player-seasons (nationality = league country), n (%)", n_pct(domestic.sum(), n))
    # Nationality belongs to the player, so it is counted once per unique player.
    players = df.drop_duplicates("player_id")
    top = players["nationality"].value_counts().head(5)
    add(s, "Most common nationalities among unique players, n (%)",
        "; ".join(f"{k} {n_pct(v, len(players))}" for k, v in top.items()))
    return rows


def build_facts(df: pd.DataFrame) -> dict:
    seasons_per_player = df.groupby("player_id")["season"].nunique()
    return {
        "player_seasons": len(df),
        "unique_players": df["player_id"].nunique(),
        "clubs": df["Current Club"].nunique(),
        "club_seasons": df["club_season"].nunique(),
        "nationalities": df["nationality"].nunique(),
        "age_mean": round(df["age"].mean(), 1),
        "age_sd": round(df["age"].std(), 1),
        "minutes_median": float(df["minutes_played_overall"].median()),
        "players_in_1_season": int((seasons_per_player == 1).sum()),
        "players_in_all_seasons": int((seasons_per_player == df["season"].nunique()).sum()),
        "players_in_more_than_one_club_status": int((df.groupby("player_id")["y"].nunique() > 1).sum()),
        "rows_from_same_season_transfers": int(df.duplicated(["player_id", "season"], keep=False).sum()),
        "position_counts": df["position"].value_counts().reindex(POSITION_ORDER).to_dict(),
        "club_status_counts": df["y"].value_counts().rename({1: "UCL", 0: "Other", -1: "Relegated"}).to_dict(),
    }


def to_markdown(rows: list[tuple[str, str, str]]) -> str:
    lines = ["| Characteristic | Value |", "|---|---|"]
    current = None
    for section, label, value in rows:
        if section != current:
            lines.append(f"| **{section}** | |")
            current = section
        lines.append(f"| {label} | {value} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(RUN_DIR / "data" / "data.parquet")

    # Names are not unique, so a player is name + birthday.
    # One La Liga season stores the name under a BOM-mangled "full_name" header.
    df["player_id"] = df["full_name"].fillna(df["›full_name"]) + "|" + df["birthday"].astype(str)
    df["club_season"] = df["Current Club"] + "|" + df["season"]

    rows = build_table(df)

    pd.DataFrame(rows, columns=["Section", "Characteristic", "Value"]).to_csv(
        OUT_DIR / "table_data_characteristics.csv", index=False
    )
    (OUT_DIR / "data_characteristics.md").write_text(to_markdown(rows), encoding="utf-8")
    with open(OUT_DIR / "facts.json", "w", encoding="utf-8") as f:
        json.dump(build_facts(df), f, indent=2, ensure_ascii=False, default=int)

    print(to_markdown(rows))
    print(f"Wrote {OUT_DIR}/")


if __name__ == "__main__":
    main()
