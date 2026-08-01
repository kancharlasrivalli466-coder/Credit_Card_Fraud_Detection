"""Data loading, cleaning, splitting and feature scaling.

The public entry point is `build_datasets()`, which returns train/test
matrices plus the fitted scaler so the exact same transformation can be
re-applied at inference time inside the Streamlit app.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    RANDOM_STATE,
    RAW_DATA_PATH,
    SCALE_COLS,
    TARGET_COL,
    TEST_SIZE,
)


def load_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load creditcard.csv. Falls back to a synthetic sample if absent.

    The real dataset (Kaggle "Credit Card Fraud Detection", 284 807 rows)
    should be placed at data/creditcard.csv. The synthetic fallback keeps the
    pipeline runnable end-to-end for demos and CI.
    """
    if path.exists():
        return pd.read_csv(path)

    print(f"[warn] {path} not found - generating a synthetic stand-in dataset.")
    return _synthetic_dataset()


def _synthetic_dataset(n_rows: int = 20_000, fraud_rate: float = 0.0017) -> pd.DataFrame:
    """Create a dataset with the same schema/imbalance as creditcard.csv."""
    rng = np.random.default_rng(RANDOM_STATE)
    n_fraud = max(int(n_rows * fraud_rate), 30)
    n_legit = n_rows - n_fraud

    # Legitimate transactions: standard normal PCA components.
    legit = rng.normal(0, 1, size=(n_legit, 28))
    # Fraudulent transactions: shifted / wider distribution -> separable signal.
    fraud = rng.normal(1.8, 1.6, size=(n_fraud, 28))

    features = np.vstack([legit, fraud])
    df = pd.DataFrame(features, columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = rng.uniform(0, 172_792, size=n_rows)
    df["Amount"] = np.abs(rng.lognormal(3, 1.2, size=n_rows)).round(2)
    df[TARGET_COL] = np.r_[np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)]

    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df[["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", TARGET_COL]]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates and rows with missing values, then reset the index."""
    before = len(df)
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    print(f"[info] cleaning removed {before - len(df)} rows ({len(df)} remain)")
    return df


def split_features_target(df: pd.DataFrame):
    """Separate the feature matrix X from the binary target y."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)
    return X, y


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Standardise Time and Amount (V1..V28 already come from PCA).

    The scaler is fitted on the training split ONLY to avoid data leakage.
    """
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])
    return X_train, X_test, scaler


def build_datasets():
    """Full preprocessing pipeline -> (X_train, X_test, y_train, y_test, scaler)."""
    df = clean_data(load_data())
    X, y = split_features_target(df)

    # Stratified split preserves the tiny fraud ratio in both splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    X_train, X_test, scaler = scale_features(X_train, X_test)
    print(
        f"[info] train={X_train.shape} test={X_test.shape} "
        f"| fraud in train={int(y_train.sum())} test={int(y_test.sum())}"
    )
    return X_train, X_test, y_train, y_test, scaler
