"""
models.py
=========
Model definitions and training for both tasks:
  - Multiclass: predict quality score (3-9)
  - Binary: predict Standard vs Premium
"""

import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

MODEL_COLORS = {
    "Random Forest":      "#2e86ab",
    "XGBoost":            "#a23b72",
    "Gradient Boosting":  "#f18f01",
    "Extra Trees":        "#4a7c59",
    "Neural Network":     "#c73e1d",
}


def _build_models(task: str) -> dict:
    xgb_obj  = "multi:softprob" if task == "score" else "binary:logistic"
    xgb_eval = "mlogloss"       if task == "score" else "logloss"

    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            objective=xgb_obj, eval_metric=xgb_eval,
            random_state=42, verbosity=0,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=4, random_state=42,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(256, 128, 64), max_iter=500,
            early_stopping=True, random_state=42,
            learning_rate_init=0.001,
        ),
    }


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────
def train_all(X_train: np.ndarray,
              y_score_train: np.ndarray,
              y_bin_train: np.ndarray) -> dict:
    """
    Train each model on both tasks.
    XGBoost requires 0-based class labels, so we remap score labels
    (e.g. 3-9 -> 0-6) and store the offset for inverse-mapping at inference.
    """
    # Remap quality scores to 0-based for XGBoost compatibility
    score_offset = int(y_score_train.min())   # e.g. 3
    y_score_remapped = y_score_train - score_offset

    results = {}
    score_models  = _build_models("score")
    binary_models = _build_models("binary")

    for name in score_models:
        print(f"   Training {name} — quality score ...")
        # XGBoost uses remapped labels; all others use original labels
        if name == "XGBoost":
            score_models[name].fit(X_train, y_score_remapped)
        else:
            score_models[name].fit(X_train, y_score_train)

        print(f"   Training {name} — binary (Standard/Premium) ...")
        binary_models[name].fit(X_train, y_bin_train)

        results[name] = {
            "score_model":   score_models[name],
            "binary_model":  binary_models[name],
            "score_offset":  score_offset if name == "XGBoost" else 0,
        }

    return results


def predict_score_all(trained: dict, X: np.ndarray) -> dict:
    """Return predicted quality score, reversing XGBoost label offset."""
    preds = {}
    for name, info in trained.items():
        raw = int(info["score_model"].predict(X)[0])
        preds[name] = raw + info["score_offset"]
    return preds


def predict_binary_proba_all(trained: dict, X: np.ndarray) -> dict:
    """Return Premium probability (class 1) from every model."""
    return {
        name: float(info["binary_model"].predict_proba(X)[0][1])
        for name, info in trained.items()
    }


def get_feature_importances(trained: dict, feature_cols: list) -> dict:
    """Return feature importances for tree-based models."""
    tree_models = {
        k: v["score_model"] for k, v in trained.items()
        if hasattr(v["score_model"], "feature_importances_")
    }
    return {
        name: dict(zip(feature_cols, model.feature_importances_))
        for name, model in tree_models.items()
    }