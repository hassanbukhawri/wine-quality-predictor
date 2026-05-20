"""
evaluation.py
=============
Metrics computation and chart generation:
  - Classification report (per-class)
  - Confusion matrix per model
  - ROC curve (binary task)
  - Feature importance chart
  - Data explorer charts (distributions, heatmap)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
)
from models import MODEL_COLORS
from data_loader import FEATURE_COLS, BINARY_LABELS


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────
def evaluate_all(trained: dict,
                 X_test: np.ndarray,
                 y_score_test: np.ndarray,
                 y_bin_test: np.ndarray) -> dict:
    """Compute metrics for both tasks across all models."""
    metrics = {}
    for name, info in trained.items():
        y_score_pred = info["score_model"].predict(X_test) + info.get("score_offset", 0)
        y_bin_pred   = info["binary_model"].predict(X_test)
        y_bin_prob   = info["binary_model"].predict_proba(X_test)[:, 1]

        metrics[name] = {
            # Multiclass
            "score_acc":    round(accuracy_score(y_score_test, y_score_pred), 4),
            "score_f1":     round(f1_score(y_score_test, y_score_pred,
                                           average="weighted", zero_division=0), 4),
            "score_pred":   y_score_pred,
            # Binary
            "bin_acc":      round(accuracy_score(y_bin_test, y_bin_pred), 4),
            "bin_f1":       round(f1_score(y_bin_test, y_bin_pred, zero_division=0), 4),
            "bin_auc":      round(roc_auc_score(y_bin_test, y_bin_prob), 4),
            "bin_pred":     y_bin_pred,
            "bin_prob":     y_bin_prob,
        }
    return metrics


def make_metrics_html(metrics: dict) -> str:
    score_keys = ["score_acc", "score_f1"]
    bin_keys   = ["bin_acc", "bin_f1", "bin_auc"]
    all_keys   = score_keys + bin_keys
    labels     = ["Score Acc", "Score F1 (w)", "Binary Acc", "Binary F1", "ROC-AUC"]
    best = {k: max(metrics, key=lambda m: metrics[m][k]) for k in all_keys}

    rows = ""
    for name, m in metrics.items():
        color = MODEL_COLORS[name]
        cells = ""
        for k, lbl in zip(all_keys, labels):
            badge = " (*)" if best[k] == name else ""
            cells += f"<td style='padding:6px 12px;text-align:center'>{m[k]:.4f}{badge}</td>"
        rows += (
            f"<tr>"
            f"<td style='padding:6px 14px;font-weight:600;color:{color}'>{name}</td>"
            f"{cells}</tr>"
        )

    headers = "".join(f"<th style='padding:8px 12px'>{l}</th>" for l in labels)
    return (
        "<table style='border-collapse:collapse;width:100%;font-size:14px'>"
        f"<thead><tr style='background:#f0f0f0'>"
        f"<th style='padding:8px 14px;text-align:left'>Model</th>{headers}"
        f"</tr></thead><tbody>{rows}</tbody></table>"
        "<p style='font-size:12px;color:#888;margin-top:6px'>(*) = best in column</p>"
    )


# ─────────────────────────────────────────────
# Confusion Matrix
# ─────────────────────────────────────────────
def make_confusion_matrix_chart(metrics: dict, y_score_test: np.ndarray) -> plt.Figure:
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.5))
    fig.suptitle("Confusion Matrices — Quality Score", fontsize=13, fontweight="bold")
    if n == 1:
        axes = [axes]

    for ax, (name, m) in zip(axes, metrics.items()):
        labels_present = sorted(np.unique(np.concatenate([y_score_test, m["score_pred"]])))
        cm = confusion_matrix(y_score_test, m["score_pred"], labels=labels_present)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=9, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual", fontsize=8)
        ax.set_xticks(range(len(labels_present)))
        ax.set_yticks(range(len(labels_present)))
        ax.set_xticklabels(labels_present, fontsize=7)
        ax.set_yticklabels(labels_present, fontsize=7)
        for i in range(len(labels_present)):
            for j in range(len(labels_present)):
                val = cm[i, j]
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=7, color="white" if val > cm.max() * 0.5 else "black")
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# ROC Curve
# ─────────────────────────────────────────────
def make_roc_chart(metrics: dict, y_bin_test: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, m in metrics.items():
        fpr, tpr, _ = roc_curve(y_bin_test, m["bin_prob"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={m['bin_auc']:.3f})",
                color=MODEL_COLORS[name], linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves — Binary Classification (Standard vs Premium)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# Feature Importance
# ─────────────────────────────────────────────
def make_feature_importance_chart(importances: dict) -> plt.Figure:
    n = len(importances)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    fig.suptitle("Feature Importance — Quality Score Task",
                 fontsize=13, fontweight="bold")
    if n == 1:
        axes = [axes]

    for ax, (name, imp_dict) in zip(axes, importances.items()):
        features = list(imp_dict.keys())
        values   = list(imp_dict.values())
        idx      = np.argsort(values)
        ax.barh([features[i] for i in idx], [values[i] for i in idx],
                color=MODEL_COLORS[name])
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Importance", fontsize=8)
        ax.xaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# Data Explorer Charts
# ─────────────────────────────────────────────
def make_quality_distribution_chart(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Quality Score Distribution", fontsize=13, fontweight="bold")

    # By wine type
    for wine_type, label, color in [(0, "Red", "#c0392b"), (1, "White", "#f39c12")]:
        subset = df[df["wine_type"] == wine_type]["quality"]
        counts = subset.value_counts().sort_index()
        axes[0].bar(counts.index + (0.2 if wine_type == 1 else -0.2),
                    counts.values, width=0.35, label=label, color=color, alpha=0.8)
    axes[0].set_xlabel("Quality Score", fontsize=11)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].set_title("Score Distribution by Wine Type", fontsize=11)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Binary distribution
    binary_counts = df["quality_binary"].value_counts().sort_index()
    colors = ["#7f8c8d", "#2e86ab"]
    axes[1].bar([BINARY_LABELS[k] for k in binary_counts.index],
                binary_counts.values, color=colors, width=0.4)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].set_title("Standard vs Premium Distribution", fontsize=11)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for i, v in enumerate(binary_counts.values):
        axes[1].text(i, v + 20, str(v), ha="center", fontsize=10)

    plt.tight_layout()
    return fig


def make_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 8))
    cols    = FEATURE_COLS + ["quality"]
    corr    = df[cols].corr()
    mask    = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def make_feature_box_chart(df: pd.DataFrame, feature: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4))
    scores  = sorted(df["quality"].unique())
    data    = [df[df["quality"] == s][feature].values for s in scores]
    bp      = ax.boxplot(data, labels=scores, patch_artist=True)
    cmap    = plt.cm.RdYlGn
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(cmap(i / len(scores)))
    ax.set_xlabel("Quality Score", fontsize=11)
    ax.set_ylabel(feature, fontsize=11)
    ax.set_title(f"{feature} by Quality Score", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig