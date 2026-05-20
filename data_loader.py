"""
data_loader.py
==============
Downloads, merges, and preprocesses the UCI Wine Quality dataset
(red + white combined). Produces both a multiclass target (score 3-9)
and a binary target (Standard / Premium).
"""

import io
import requests
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ── URLs ──────────────────────────────────────────────────────────────────────
URL_RED   = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
URL_WHITE = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"

FEATURE_COLS = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]
TARGET_SCORE  = "quality"
TARGET_BINARY = "quality_binary"   # 0 = Standard (<=5), 1 = Premium (>=6)
BINARY_LABELS = {0: "Standard", 1: "Premium"}


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────
def load_data() -> dict:
    """
    Pipeline: download red + white -> merge -> engineer features
    -> split -> scale.

    Returns dict with all data needed by models and UI.
    """
    pipeline_log = []

    # Step 1: Download
    pipeline_log.append(("Download", "Fetching red wine CSV from UCI ..."))
    df_red = _fetch(URL_RED)
    df_red["wine_type"] = 0   # 0 = red

    pipeline_log.append(("Download", "Fetching white wine CSV from UCI ..."))
    df_white = _fetch(URL_WHITE)
    df_white["wine_type"] = 1  # 1 = white

    pipeline_log.append(("Download",
        f"Loaded {len(df_red):,} red + {len(df_white):,} white = "
        f"{len(df_red)+len(df_white):,} total rows"))

    # Step 2: Merge
    df = pd.concat([df_red, df_white], ignore_index=True)
    df.dropna(inplace=True)
    pipeline_log.append(("Merge", f"Combined dataset: {df.shape[0]:,} rows, {df.shape[1]} columns"))

    df_raw = df.copy()

    # Step 3: Binary label
    df[TARGET_BINARY] = (df[TARGET_SCORE] >= 6).astype(int)
    pipeline_log.append(("Feature Engineering",
        f"Binary label: Standard (<=5) = {(df[TARGET_BINARY]==0).sum():,}, "
        f"Premium (>=6) = {(df[TARGET_BINARY]==1).sum():,}"))

    # Step 4: Split features
    feature_cols_full = FEATURE_COLS + ["wine_type"]

    X = df[feature_cols_full].values.astype(float)
    y_score  = df[TARGET_SCORE].values.astype(int)
    y_binary = df[TARGET_BINARY].values.astype(int)

    # Step 5: Train/test split (stratify on binary for balance)
    (X_train, X_test,
     y_score_train, y_score_test,
     y_bin_train, y_bin_test) = _split(X, y_score, y_binary)

    pipeline_log.append(("Split",
        f"Train: {len(X_train):,}  Test: {len(X_test):,}  (80/20 stratified)"))

    # Step 6: Scale
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    pipeline_log.append(("Scaling", "StandardScaler applied — mean=0, std=1"))

    return {
        "df_raw":          df_raw,
        "df":              df,
        "X_train":         X_train,
        "X_test":          X_test,
        "y_score_train":   y_score_train,
        "y_score_test":    y_score_test,
        "y_bin_train":     y_bin_train,
        "y_bin_test":      y_bin_test,
        "feature_cols":    feature_cols_full,
        "scaler":          scaler,
        "pipeline_log":    pipeline_log,
        "df_red":          df_red,
        "df_white":        df_white,
    }


def encode_input(raw: dict, scaler, feature_cols: list) -> np.ndarray:
    """Scale a single wine input dict for inference."""
    row = {col: float(raw[col]) for col in feature_cols}
    arr = pd.DataFrame([row])[feature_cols].values.astype(float)
    return scaler.transform(arr)


# ─────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────
def _fetch(url: str) -> pd.DataFrame:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text), sep=";")


def _split(X, y_score, y_binary):
    idx = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.2, random_state=42, stratify=y_binary
    )
    return (
        X[train_idx], X[test_idx],
        y_score[train_idx], y_score[test_idx],
        y_binary[train_idx], y_binary[test_idx],
    )
