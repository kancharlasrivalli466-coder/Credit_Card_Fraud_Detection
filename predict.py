"""Inference utilities shared by the CLI and the Streamlit app."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from config import BEST_MODEL_PATH, SCALE_COLS, SCALER_PATH, TARGET_COL


def load_artifacts():
    """Load the saved model bundle and the fitted scaler."""
    if not BEST_MODEL_PATH.exists() or not SCALER_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts missing. Run `python src/train_model.py` first."
        )
    bundle = joblib.load(BEST_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return bundle, scaler


def prepare_frame(df: pd.DataFrame, bundle, scaler) -> pd.DataFrame:
    """Align columns to the training schema and apply the fitted scaler."""
    features = bundle["feature_names"]
    df = df.drop(columns=[TARGET_COL], errors="ignore").copy()

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[features]
    df[SCALE_COLS] = scaler.transform(df[SCALE_COLS])
    return df


def predict(df: pd.DataFrame, threshold: float = 0.5):
    """Return (labels, fraud_probabilities) for a raw (unscaled) dataframe."""
    bundle, scaler = load_artifacts()
    X = prepare_frame(df, bundle, scaler)
    proba = bundle["model"].predict_proba(X)[:, 1]
    labels = (proba >= threshold).astype(int)
    return labels, proba


if __name__ == "__main__":
    # Tiny smoke test with a zero-filled transaction.
    bundle, _ = load_artifacts()
    row = pd.DataFrame([{c: 0.0 for c in bundle["feature_names"]}])
    labels, proba = predict(row)
    print(f"model={bundle['model_name']} label={labels[0]} fraud_probability={proba[0]:.4f}")
