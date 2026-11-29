import logging

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    get_scorer,
)

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from matplotlib import pyplot as plt

from src.log import get_handler
from src.models import PARAM_DISTRIBUTIONS


# Setup logging
handler = get_handler()
log = logging.getLogger(__name__)
log.handlers[:] = []
log.addHandler(handler)
log.setLevel(logging.DEBUG)


def evaluate_model(y_true, y_pred):
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred))
    print("Confusion Matrix:\n")
    print(confusion_matrix(y_true, y_pred))


SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}


def get_models(random_state=42):
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(random_state=random_state),
        "RandomForestClassifier": RandomForestClassifier(random_state=random_state),
        "AdaBoostClassifier": AdaBoostClassifier(random_state=random_state),
        "XGBClassifier": XGBClassifier(
            random_state=random_state, eval_metric="logloss"
        ),
        "SVC": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(probability=False, random_state=random_state)),
            ]
        ),
    }


def get_cv(groups=None, n_splits=5, random_state=42):
    """
    StratifiedGroupKFold when `groups` (club-season IDs) are given, so a group
    never lands in both the training and validation folds; StratifiedKFold otherwise.
    """
    if groups is not None:
        return StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _as_groups_array(groups):
    """
    Accept groups as a 1-column DataFrame (as loaded from parquet), Series or
    array, and return a plain object array (avoids Arrow-backed string issues).
    """
    if groups is None:
        return None
    if isinstance(groups, pd.DataFrame):
        groups = groups.iloc[:, 0]
    return pd.Series(groups).to_numpy(dtype=object)


def cross_validate_models(X, y, models=None, n_splits=5, random_state=42, groups=None):
    groups = _as_groups_array(groups)
    cv = get_cv(groups, n_splits, random_state)
    models = models or get_models(random_state)
    rows = []

    for name, model in models.items():
        cv_results = cross_validate(
            model, X, y, groups=groups, cv=cv, scoring=SCORING, n_jobs=-1
        )
        row = {"Model": name}
        for metric in SCORING:
            mean = cv_results[f"test_{metric}"].mean()
            std = cv_results[f"test_{metric}"].std()
            row[metric] = f"{mean:.3f} ± {std:.3f}"
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")
    sort_key = df["balanced_accuracy"].str.split(" ±").str[0].astype(float)
    return df.loc[sort_key.sort_values(ascending=False).index]


def plot_position_confusion_matrices(
    y_goalkeeper_test,
    y_pred_goalkeeper,
    y_defender_test,
    y_pred_defender,
    y_midfielder_test,
    y_pred_midfielder,
    y_forward_test,
    y_pred_forward,
    suptitle=None,
):
    positions = [
        ("Goalkeeper", y_goalkeeper_test, y_pred_goalkeeper),
        ("Defender", y_defender_test, y_pred_defender),
        ("Midfielder", y_midfielder_test, y_pred_midfielder),
        ("Forward", y_forward_test, y_pred_forward),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(7, 3))

    for ax, (name, y_test, y_pred) in zip(axes, positions):
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(name)

    if suptitle:
        plt.suptitle(suptitle)
    plt.tight_layout()
    plt.show()


def get_predictions(X_train, y_train, X_test):
    clf = RandomForestClassifier(random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    return clf.predict(X_test)


def tune_models(
    X_train,
    y_train,
    n_iter=20,
    n_splits=5,
    random_state=42,
    error_score="raise",
    groups=None,
):
    if groups is None:
        log.warning("⚠️ Not using group-aware cross-validation.")

    cv = get_cv(groups, n_splits, random_state)
    models = get_models(random_state)
    tuned_models = {}

    for name, model in models.items():
        print(f"Tuning {name}...")
        search = RandomizedSearchCV(
            model,
            param_distributions=PARAM_DISTRIBUTIONS[name],
            n_iter=n_iter,
            scoring="balanced_accuracy",
            cv=cv,
            n_jobs=-3,
            random_state=random_state,
            error_score=error_score,
        )
        search.fit(X_train, y_train, groups=groups)
        tuned_models[name] = search.best_estimator_
        print(f"{name} best params: {search.best_params_}")

    return tuned_models


def nested_cross_validate_models(
    X,
    y,
    groups,
    n_iter=20,
    n_outer=5,
    n_inner=5,
    random_state=42,
    error_score="raise",
):
    """
    Nested cross-validation: unbiased CV estimate of the *tuned* models.

    For each outer fold, a fresh RandomizedSearchCV (balanced accuracy, inner
    group-aware CV) is run on the other outer folds only, and the refit best
    model is scored once on the held-out outer fold. The outer fold therefore
    never influences the hyperparameters it is scored with.

    Returns (summary, best_params): summary has the same "mean ± std" format as
    cross_validate_models; best_params is {model name: [best params per outer fold]}.
    """
    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    groups = _as_groups_array(groups)

    outer_cv = get_cv(groups, n_outer, random_state)
    inner_cv = get_cv(groups, n_inner, random_state)
    scorers = {metric: get_scorer(scoring) for metric, scoring in SCORING.items()}
    outer_folds = list(outer_cv.split(X, y, groups))

    rows = []
    best_params = {}
    for name, model in get_models(random_state).items():
        print(f"Nested CV {name}...")
        fold_scores = {metric: [] for metric in SCORING}
        best_params[name] = []

        for train_idx, test_idx in outer_folds:
            search = RandomizedSearchCV(
                model,
                param_distributions=PARAM_DISTRIBUTIONS[name],
                n_iter=n_iter,
                scoring="balanced_accuracy",
                cv=inner_cv,
                n_jobs=-3,
                random_state=random_state,
                error_score=error_score,
            )
            search.fit(X.iloc[train_idx], y.iloc[train_idx], groups=groups[train_idx])
            best_params[name].append(search.best_params_)

            for metric, scorer in scorers.items():
                fold_scores[metric].append(
                    scorer(search.best_estimator_, X.iloc[test_idx], y.iloc[test_idx])
                )

        row = {"Model": name}
        for metric, scores in fold_scores.items():
            row[metric] = f"{np.mean(scores):.3f} ± {np.std(scores):.3f}"
        rows.append(row)

    summary = pd.DataFrame(rows).set_index("Model")
    sort_key = summary["balanced_accuracy"].str.split(" ±").str[0].astype(float)
    return summary.loc[sort_key.sort_values(ascending=False).index], best_params


def get_tuned_predictions(tuned_models, summary, X_test, selected_model=None):
    if selected_model is not None:
        best_name = selected_model
    else:
        best_name = summary.index[0]  # summary zaten balanced_accuracy'ye göre sıralı
    print(f"Best model selected: {best_name}")
    best_model = tuned_models[best_name]
    return best_model.predict(X_test)


def compare_models_default_vs_tuned(X, y, tuned_models, groups=None):
    if groups is None:
        log.warning("⚠️ Not using group-aware cross-validation.")

    summary_default = cross_validate_models(X, y, groups=groups)
    summary_tuned = cross_validate_models(X, y, models=tuned_models, groups=groups)

    summary_default["Kind"] = "Default"
    summary_tuned["Kind"] = "Tuned"

    comparison = pd.concat([summary_default, summary_tuned])
    comparison = (
        comparison.reset_index()
        .set_index(["Model", "Kind"])
        .sort_index(level="Model")
    )
    return comparison


def tuned_scores(X_train, y_train, tuned_models, groups=None):
    return cross_validate_models(X_train, y_train, models=tuned_models, groups=groups)


def evaluate_all_positions(
    y_goalkeeper_test,
    y_pred_goalkeeper,
    y_defender_test,
    y_pred_defender,
    y_midfielder_test,
    y_pred_midfielder,
    y_forward_test,
    y_pred_forward,
):
    positions = [
        ("Goalkeeper", y_goalkeeper_test, y_pred_goalkeeper),
        ("Defender", y_defender_test, y_pred_defender),
        ("Midfielder", y_midfielder_test, y_pred_midfielder),
        ("Forward", y_forward_test, y_pred_forward),
    ]

    for i, (name, y_test, y_pred) in enumerate(positions):
        print(f"{name} Model Evaluation:")
        evaluate_model(y_test, y_pred)
        if i < len(positions) - 1:
            print("\n=====================\n")


def print_tuned_models(
    tuned_goalkeeper, tuned_defender, tuned_midfielder, tuned_forward
):
    positions = [
        ("Goalkeeper", tuned_goalkeeper),
        ("Defender", tuned_defender),
        ("Midfielder", tuned_midfielder),
        ("Forward", tuned_forward),
    ]

    for name, tuned_models in positions:
        print(f"Tuned {name} Models:----------------------------------")
        print(tuned_models)


RF_PARAM_LABELS = {
    "n_estimators": "No. of Estimators",
    "max_depth": "Max Depth",
    "min_samples_split": "Min Samples Split",
    "min_samples_leaf": "Min Samples Leaf",
    "class_weight": "Class Weight",
    "max_features": "Max Features",
    "criterion": "Criterion",
}


def hyperparameter_table(
    tuned_goalkeeper,
    tuned_defender,
    tuned_midfielder,
    tuned_forward,
    selected_model="RandomForestClassifier",
    param_labels=None,
    show=True,
    caption="Selected Hyperparameters for Tuned Random Forest Models",
):
    """
    Table of the selected tuned hyperparameters per position (rows =
    hyperparameters, columns = positions). `param_labels` maps param name ->
    display name and defaults to the random forest params in RF_PARAM_LABELS.
    Displays a styled version when `show` is True and returns the DataFrame.
    """
    param_labels = param_labels or RF_PARAM_LABELS

    position_models = {
        "Goalkeeper": tuned_goalkeeper[selected_model],
        "Defender": tuned_defender[selected_model],
        "Midfielder": tuned_midfielder[selected_model],
        "Forward": tuned_forward[selected_model],
    }

    table = pd.DataFrame(
        {
            position: {param: model.get_params()[param] for param in param_labels}
            for position, model in position_models.items()
        }
    )
    table = table.rename(index=param_labels)
    table.index.name = "Hyperparameter"
    table.columns.name = "Position"

    if show:
        from IPython.display import display

        display(
            table.style.set_caption(caption)
            .set_properties(**{"text-align": "center"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "center")]}])
        )

    return table

def filter_summary_comparison(comparison: pd.DataFrame, kind: str) -> pd.DataFrame:
    return comparison[comparison.index.get_level_values("Kind") == kind]
    
