import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression

_TREE_MODEL_TYPES = (
    DecisionTreeClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    XGBClassifier,
)


# Human-readable feature labels for SHAP plots (columns: column, description).
# Relative to the repo root, like the other data paths in src/.
FEATURE_LABELS_PATH = "./data/helpers/columns_description.csv"


def get_shap_explanation(X_background, y_background, X_explain):
    """
    Fits fresh, untuned DecisionTreeClassifier, RandomForestClassifier, and
    LogisticRegression models on (X_background, y_background), then returns a
    dict of SHAP explanations {model_name: explanation} for X_explain.
    """
    models = {
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(random_state=42),
        "logistic_regression": LogisticRegression(max_iter=1000),
    }

    explanations = {}
    for name, estimator in models.items():
        estimator.fit(X_background, y_background)

        if isinstance(estimator, _TREE_MODEL_TYPES):
            explainer = shap.TreeExplainer(
                estimator, feature_perturbation="tree_path_dependent"
            )
        else:
            explainer = shap.LinearExplainer(estimator, X_background)

        explanation = explainer(X_explain)
        if explanation.values.ndim == 3:
            explanation = explanation[..., 1]

        explanations[name] = explanation

    return explanations


def plot_shap_summary_single_model(explanation, max_display=20, plot_type="bar"):
    """
    Plot a SHAP summary for a shap.Explanation returned by get_shap_explanation.
    plot_type: "bar" for mean |SHAP value| ranking, "beeswarm" for the full
    per-sample distribution.
    """
    if plot_type == "bar":
        shap.plots.bar(explanation, max_display=max_display, show=False)
    elif plot_type == "beeswarm":
        shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    else:
        raise ValueError(f"Unknown plot_type: {plot_type!r}. Use 'bar' or 'beeswarm'.")


def load_feature_labels(path=FEATURE_LABELS_PATH):
    """
    Return {column name: display label} from the labels CSV, skipping
    columns without a label.
    """
    labels = pd.read_csv(path).dropna(subset=["description"])
    return dict(zip(labels["column"], labels["description"]))


def _with_display_labels(explanation, feature_labels):
    """
    Copy of `explanation` with feature names replaced by their display labels
    (names without a label are kept as they are). SHAP values are unchanged.
    """
    return shap.Explanation(
        values=explanation.values,
        base_values=explanation.base_values,
        data=explanation.data,
        feature_names=[
            feature_labels.get(str(f), str(f)) for f in explanation.feature_names
        ],
    )


def _ordered_shap_features(explanation, max_display):
    values = np.asarray(explanation.values)
    mean_abs = np.abs(values) if values.ndim == 1 else np.abs(values).mean(axis=0)
    limit = min(max_display, mean_abs.shape[0])

    if limit <= 0:
        return []

    if limit == mean_abs.shape[0]:
        order = np.argsort(mean_abs)[::-1]
    else:
        top_idx = np.argpartition(mean_abs, -limit)[-limit:]
        order = top_idx[np.argsort(mean_abs[top_idx])[::-1]]

    feature_names = explanation.feature_names
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(mean_abs.shape[0])]

    return [str(feature_names[i]) for i in order]


def process_shap_pipeline(
    positions_shap,
    plot=True,
    model_name="random_forest",
    max_display=50,
    figsize=None,
    color_bar=False,
    show=True,
    verbose=True,
    ncols=2,
    row_gap=4.0,
    col_gap=2.0,
    suptitle=None,
    suptitle_gap=0.03,
):
    """
    Build SHAP explanations for position datasets and optionally plot summaries.

    positions_shap should contain tuples of
    (position_name, X_train, y_train, X_test).

    Plots are laid out in a grid with ncols columns (2 -> 2x2 for four positions);
    row_gap / col_gap are the padding between rows / columns, in multiples of
    the font size. suptitle, if given, is drawn as a title over the whole figure,
    with suptitle_gap (a fraction of the figure height) of extra space below it.

    Plots show the display labels from FEATURE_LABELS_PATH instead of raw
    column names (columns without a label keep their raw name).

    Returns (shap_explanations, shap_feature_order), where shap_feature_order is
    {position_name: [feature names ordered by mean absolute SHAP value]} for
    model_name. Both keep the raw column names.
    """
    positions = tuple(positions_shap)
    shap_explanations = {}
    shap_feature_order = {}

    for pos_name, X_train, y_train, X_test in positions:
        if verbose:
            print(
                f"{pos_name}: decision tree, random forest, "
                f"logistic regression ({len(X_test)} examples)..."
            )
        shap_explanations[pos_name] = get_shap_explanation(X_train, y_train, X_test)
        shap_feature_order[pos_name] = _ordered_shap_features(
            shap_explanations[pos_name][model_name], max_display
        )

    if plot and positions:
        import matplotlib.pyplot as plt

        feature_labels = load_feature_labels()
        unlabelled = sorted(
            {f for order in shap_feature_order.values() for f in order}
            - set(feature_labels)
        )
        if unlabelled and verbose:
            print(f"No display label for (raw name shown): {unlabelled}")

        ncols = min(ncols, len(positions))
        nrows = -(-len(positions) // ncols)  # ceil division
        if figsize is None:
            figsize = (10 * ncols, max(4, 0.45 * max_display) * nrows)

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        for ax in axes.ravel()[len(positions) :]:
            ax.set_visible(False)
        for ax, (pos_name, *_unused) in zip(axes.ravel(), positions):
            explanation = shap_explanations[pos_name][model_name]
            # Keep only the top features, so beeswarm has no "Sum of N other features" row.
            names = [str(f) for f in explanation.feature_names]
            top_idx = [names.index(f) for f in shap_feature_order[pos_name]]
            shap.plots.beeswarm(
                _with_display_labels(explanation[:, top_idx], feature_labels),
                ax=ax,
                show=False,
                plot_size=None,
                color_bar=color_bar,
                max_display=len(top_idx),
            )
            ax.set_title(pos_name)

        top = 1.0
        if suptitle:
            fig.suptitle(suptitle, fontsize=16)
            top -= suptitle_gap
        plt.tight_layout(h_pad=row_gap, w_pad=col_gap, rect=(0, 0, 1, top))
        if show:
            plt.show()

    return shap_explanations, shap_feature_order
