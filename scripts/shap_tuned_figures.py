"""
Figures 4-5: SHAP summary plots (top 10 features) of the tuned random forest,
one 2x2 figure per study, plus the top-10 tables.

Run from the repo root after Study_01.ipynb and Study_02.ipynb (defaults to the
most recent run folder in outputs/):

    uv run python -m scripts.shap_tuned_figures [RUN_DIR] [--dpi 600]

Steps, per study (1: UCL vs. Non-UCL, 2: UCL vs. Relegated):

1. Load the club-season splits from RUN_DIR and prepare X / y / groups exactly as
   Study_01.ipynb / Study_02.ipynb do (Study 2 drops label-0 rows first and
   realigns the groups; LABEL_MAP per study).
2. Re-run `tune_models(..., n_iter=100, groups=groups_<position>_train)`,
   restricted to RandomForestClassifier (see `tune_rf`), and check the best
   hyperparameters against the run's notebook output
   (RUN_DIR/results/study_0N/hyperparameters_tuned_rf.csv).
3. SHAP as in the tuned-RF SHAP cell of Study_0N.ipynb: `process_shap_pipeline`
   with `get_shap_explanation` swapped for a TreeExplainer on the tuned RF
   (tree_path_dependent, positive-class slice), single-column plot settings
   (ncols=1, figsize=(7, 18), row_gap=3.0, ...). The top-10 order is checked
   against RUN_DIR/shap_top10_default_vs_tuned_study_0N.csv (column tuned_rf).
4. Save the single-column figure the way Jupyter's inline backend does
   (dpi=100, bbox_inches="tight"), then build the 2x2 composite: crop the
   50-pixel title, cut the four panels and paste them in a 2x2 grid with a
   30-pixel gap.

If either check fails, the script stops before writing any figure.

Writes to RUN_DIR/figures: figure_4_tuned.png, figure_5_tuned.png,
top10_features_tuned_study_01.csv, top10_features_tuned_study_02.csv
(and the single-column renders *_1col.png). The top-10 tables include the mean
|SHAP| and spearman_value_vs_shap, the Spearman correlation between a feature's
value and its SHAP value (> 0: higher values favour UCL).

`--dpi N` (default 100) renders at N dpi instead, for print resolution. All
pixel constants below (title crop, panel rows, margins, gap, tile width) are
given for 100 dpi and scale with N/100. A run with N != 100 writes
figure_{4,5}_tuned_<N>dpi.png and *_tuned_1col_<N>dpi.png (with N-dpi metadata)
and leaves the 100-dpi files alone. The tuning and both checks run as before.
The paper uses the 600-dpi renders (--dpi 600).
"""

import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # repo root, so `import src` works when run by path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from PIL import Image  # noqa: E402

import src.eval as ev  # noqa: E402
import src.explanations as ex  # noqa: E402
from src.helpers import drop_zero_labels, fix_labels, latest_run_dir  # noqa: E402

DPI = 100  # parsed before RUN_DIR, which takes the remaining argument
if "--dpi" in sys.argv:
    _i = sys.argv.index("--dpi")
    DPI = int(sys.argv[_i + 1])
    del sys.argv[_i : _i + 2]
RUN_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run_dir()
INTERIM_DIR = RUN_DIR / "data" / "interim"
OUT_DIR = RUN_DIR / "figures"

N_ITER = 100
POSITIONS = ["goalkeeper", "defender", "midfielder", "forward"]
SPLIT_NAMES = ["X_train", "X_test", "y_train", "y_test", "groups_train"]

STUDIES = {
    1: {
        "label_map": {1: 1, 0: 0, -1: 0},
        "drop_zero": False,
        "suptitle": "Study 1: UCL vs. Non-UCL",
        "figure": "figure_4",
    },
    2: {
        "label_map": {1: 1, -1: 0},
        "drop_zero": True,
        "suptitle": "Study 2: UCL vs. Relegated",
        "figure": "figure_5",
    },
}

# Expected hyperparameters: the run's Study notebooks (hyperparameter_table output,
# exported to RUN_DIR/results/study_0N/hyperparameters_tuned_rf.csv; rows = display
# labels from src.eval.RF_PARAM_LABELS, columns = positions). Read as strings and
# compared as strings (None <-> empty cell).
def expected_params(study):
    table = pd.read_csv(
        RUN_DIR / "results" / f"study_0{study}" / "hyperparameters_tuned_rf.csv",
        index_col=0, dtype=str, keep_default_na=False,
    )
    label_to_key = {v: k for k, v in ev.RF_PARAM_LABELS.items()}
    table.index = [label_to_key[i] for i in table.index]
    return {
        position: tuple(table.loc[k, position] or "None" for k in PARAM_KEYS)
        for position in table.columns
    }


PARAM_KEYS = (
    "n_estimators",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "class_weight",
    "max_features",
    "criterion",
)

# Same plot call as the tuned-RF SHAP cell of Study_0N.ipynb.
PLOT_KWARGS = dict(
    plot=True,
    model_name="random_forest",
    max_display=10,
    ncols=1,
    figsize=(7, 18),
    color_bar=False,
    show=False,
    verbose=False,
    row_gap=3.0,
    suptitle_gap=0.02,
)
INLINE_DPI = 100  # Jupyter inline backend: figure.dpi, bbox_inches="tight"
SCALE = DPI / INLINE_DPI
SUFFIX = "" if DPI == INLINE_DPI else f"_{DPI}dpi"


def px(v):
    """A pixel constant given at 100 dpi, scaled to DPI."""
    return round(v * SCALE)


# 2x2 composite layout.
SINGLE_COL_HEIGHT = 1769  # height of the single-column render
TITLE_CROP = 50  # rows removed from the top (printed suptitle)
PANEL_ROWS = [(62, 454), (497, 889), (931, 1323), (1366, 1758)]  # in the uncropped render
PANEL_MARGIN = 6
GRID_GAP = 30
# Minimum tile width per study (figure 4: 2 * 694 + 30 px wide, figure 5: 2 * 693 + 30).
TARGET_TILE_WIDTH = {1: 694, 2: 693}


def load_study_data(study):
    """X_train, X_test, y_train, y_test, groups_train per position, prepared as in the notebook."""
    cfg = STUDIES[study]
    data = {}
    for position in POSITIONS:
        s = {n: pd.read_parquet(INTERIM_DIR / f"{position}_{n}.parquet") for n in SPLIT_NAMES}
        X_train, X_test, y_train, y_test = s["X_train"], s["X_test"], s["y_train"], s["y_test"]
        groups_train = s["groups_train"]["group_id"]
        if cfg["drop_zero"]:
            X_train, y_train = drop_zero_labels(X_train, y_train)
            X_test, y_test = drop_zero_labels(X_test, y_test)
            groups_train = groups_train.loc[X_train.index]
        assert groups_train.index.equals(X_train.index)
        y_train = fix_labels(y_train, cfg["label_map"])
        y_test = fix_labels(y_test, cfg["label_map"])
        data[position.capitalize()] = (X_train, X_test, y_train, y_test, groups_train)
    return data


def tune_rf(X_train, y_train, groups_train):
    """
    `tune_models` restricted to RandomForestClassifier. Each model gets its own
    RandomizedSearchCV (int random_state, so a fresh sampler; the CV splitter is
    seeded the same way; RF has random_state=42), so the RF search does not
    depend on the other models and gives the same result as the full call.
    """
    original_get_models = ev.get_models
    ev.get_models = lambda random_state=42: {
        "RandomForestClassifier": original_get_models(random_state)["RandomForestClassifier"]
    }
    try:
        tuned = ev.tune_models(X_train, y_train, n_iter=N_ITER, groups=groups_train)
    finally:
        ev.get_models = original_get_models
    return tuned["RandomForestClassifier"]


def check_params(study, tuned):
    mismatches = []
    expected_all = expected_params(study)
    for position, model in tuned.items():
        params = model.get_params()
        got = tuple(str(params[k]) for k in PARAM_KEYS)
        expected = expected_all[position]
        status = "OK" if got == expected else "MISMATCH"
        print(f"  Study {study} {position:<10} {status}: {dict(zip(PARAM_KEYS, got))}")
        if got != expected:
            mismatches.append((position, got, expected))
    return mismatches


def shap_tuned(positions_shap, tuned_rf, suptitle):
    """Tuned-RF SHAP cell of Study_0N.ipynb: process_shap_pipeline with the tuned RF."""
    by_test_id = {id(X_test): tuned_rf[name] for name, _, _, X_test in positions_shap}

    def shap_with_tuned_rf(X_background, y_background, X_explain):
        model = by_test_id[id(X_explain)]  # no new model, no new fit
        explanation = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")(X_explain)
        if explanation.values.ndim == 3:
            explanation = explanation[..., 1]  # positive class (UCL)
        return {"random_forest": explanation}

    original = ex.get_shap_explanation
    ex.get_shap_explanation = shap_with_tuned_rf
    try:
        np.random.seed(0)  # beeswarm draws points in a random order (global NumPy state)
        explanations, order = ex.process_shap_pipeline(positions_shap, suptitle=suptitle, **PLOT_KWARGS)
    finally:
        ex.get_shap_explanation = original
    return explanations, order


def check_top10(study, order):
    ref = pd.read_csv(RUN_DIR / f"shap_top10_default_vs_tuned_study_0{study}.csv")
    mismatches = []
    for position, features in order.items():
        expected = ref.loc[ref["position"] == position].sort_values("rank")["tuned_rf"].tolist()
        status = "OK" if features == expected else "MISMATCH"
        print(f"  Study {study} {position:<10} top-10 {status}")
        if features != expected:
            mismatches.append((position, features, expected))
    return mismatches


def top10_table(explanations, order):
    labels = ex.load_feature_labels()
    rows = []
    for position, features in order.items():
        explanation = explanations[position]["random_forest"]
        names = [str(f) for f in explanation.feature_names]
        mean_abs = np.abs(explanation.values).mean(axis=0)
        for rank, feature in enumerate(features, start=1):
            j = names.index(feature)
            # Spearman correlation between the feature value and its SHAP value
            # (> 0: higher values push towards UCL; < 0: towards the comparison group).
            rho = pd.Series(np.asarray(explanation.data)[:, j]).corr(
                pd.Series(explanation.values[:, j]), method="spearman"
            )
            rows.append(
                {
                    "position": position,
                    "rank": rank,
                    "feature": feature,
                    "display_label": labels.get(feature, feature),
                    "mean_abs_shap": mean_abs[j],
                    "spearman_value_vs_shap": rho,
                }
            )
    return pd.DataFrame(rows)


def render_single_column(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def compose_2x2(im, tile_width):
    """2x2 grid of the four stacked panels (title cropped)."""
    # At 100 dpi the height must match exactly; at other dpi, within rounding.
    if abs(im.height - px(SINGLE_COL_HEIGHT)) > (0 if DPI == INLINE_DPI else SCALE):
        raise ValueError(f"single-column render is {im.size}, expected height {px(SINGLE_COL_HEIGHT)}")
    title, margin, gap = px(TITLE_CROP), px(PANEL_MARGIN), px(GRID_GAP)
    panels = [(px(s), px(e)) for s, e in PANEL_ROWS]
    a = np.asarray(im)
    # The cut lines must fall on blank rows, so no panel content is clipped.
    for s, e in panels:
        for row in (s - margin, e + margin - 1):
            if not (a[row] == 255).all():
                raise ValueError(f"cut line at row {row} is not blank")
    im = im.crop((0, title, im.width, im.height))
    tiles = [im.crop((0, s - title - margin, im.width, e - title + margin)) for s, e in panels]
    w = max(px(tile_width), im.width)
    h = max(t.height for t in tiles)
    out = Image.new("RGB", (2 * w + gap, 2 * h + gap), "white")
    for i, t in enumerate(tiles):
        # Right-align narrower renders: the plots keep the same x position, the
        # extra white space goes to the left of the (shorter) feature labels.
        out.paste(t, ((i % 2) * (w + gap) + (w - t.width), (i // 2) * (h + gap)))
    return out


def main():
    start = time.perf_counter()
    print(f"Run folder: {RUN_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    failures = []
    for study, cfg in STUDIES.items():
        data = load_study_data(study)
        tuned = {}
        for position, (X_train, _, y_train, _, groups_train) in data.items():
            t0 = time.perf_counter()
            tuned[position] = tune_rf(X_train, y_train, groups_train)
            print(f"  tuned Study {study} {position} in {time.perf_counter() - t0:.0f} s")
        failures += [("params", study, *m) for m in check_params(study, tuned)]

        positions_shap = [(name, Xtr, ytr, Xte) for name, (Xtr, Xte, ytr, _, _) in data.items()]
        explanations, order = shap_tuned(positions_shap, tuned, cfg["suptitle"])
        failures += [("top10", study, *m) for m in check_top10(study, order)]
        results[study] = (plt.gcf(), explanations, order)

    if failures:
        for f in failures:
            print("FAILED:", f)
        raise SystemExit("Verification failed; no figures written.")

    for study, (fig, explanations, order) in results.items():
        name = STUDIES[study]["figure"]
        top10_table(explanations, order).to_csv(
            OUT_DIR / f"top10_features_tuned_study_0{study}.csv", index=False
        )
        single = render_single_column(fig)
        meta = {} if DPI == INLINE_DPI else {"dpi": (DPI, DPI)}
        single.save(OUT_DIR / f"{name}_tuned_1col{SUFFIX}.png", **meta)
        grid = compose_2x2(single, TARGET_TILE_WIDTH[study])
        grid.save(OUT_DIR / f"{name}_tuned{SUFFIX}.png", **meta)
        print(f"  {name}_tuned{SUFFIX}.png {grid.size} (single column {single.size})")

    print(f"Done in {time.perf_counter() - start:.0f} s; outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
