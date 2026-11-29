from scipy.stats import loguniform, randint, uniform
from typing import Any, Dict

PARAM_DISTRIBUTIONS: Dict[str, Dict[str, Any]] = {
    "LogisticRegression": {
        "clf__C": loguniform(1e-4, 1e4),
        "clf__penalty": ["l1", "l2"],
        "clf__solver": ["liblinear"],
        "clf__class_weight": [None, "balanced"],
    },
    "RandomForestClassifier": {
        "n_estimators": randint(50, 1000),
        "max_depth": [None, 5, 10, 15, 20, 30, 50],
        "min_samples_split": randint(2, 20),
        "min_samples_leaf": randint(1, 10),
        "max_features": ["sqrt", "log2", None],
        "class_weight": [None, "balanced", "balanced_subsample"],
    },
    "ExtraTreesClassifier": {
        "n_estimators": randint(50, 1000),
        "max_depth": [None, 5, 10, 15, 20, 30, 50],
        "min_samples_split": randint(2, 20),
        "min_samples_leaf": randint(1, 10),
        "max_features": ["sqrt", "log2", None],
        "class_weight": [None, "balanced", "balanced_subsample"],
    },
    "AdaBoostClassifier": {
        "n_estimators": randint(50, 500),
        "learning_rate": loguniform(1e-3, 10),
    },
    "SVC": {
        "clf__C": loguniform(1e-3, 1e3),
        "clf__gamma": loguniform(1e-4, 1e1),
        "clf__kernel": ["rbf", "poly", "sigmoid"],
        "clf__class_weight": [None, "balanced"],
    },
    "DecisionTreeClassifier": {
        "max_depth": [None, 5, 10, 15, 20, 30, 50],
        "min_samples_split": randint(2, 20),
        "min_samples_leaf": randint(1, 10),
        "max_features": ["sqrt", "log2", None],
        "class_weight": [None, "balanced"],
    },
    "XGBClassifier": {
        "n_estimators": randint(50, 1000),
        "max_depth": randint(3, 10),
        "learning_rate": loguniform(1e-3, 1),
        "subsample": uniform(0.5, 0.5),
        "colsample_bytree": uniform(0.5, 0.5),
    },
}
