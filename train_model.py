"""Train Logistic Regression + Random Forest, evaluate, and persist the best model.

Run:  python src/train_model.py
Outputs: models/best_model.joblib, models/scaler.joblib, reports/metrics.json
"""

from __future__ import annotations

import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from config import (
    BEST_MODEL_PATH,
    METRICS_PATH,
    RANDOM_STATE,
    SCALER_PATH,
    SELECTION_METRIC,
    ensure_dirs,
)
from data_preprocessing import build_datasets
from evaluate import compute_metrics, plot_confusion_matrix, plot_roc_curves, print_report


def get_models() -> dict:
    """Candidate models. class_weight='balanced' counteracts the class imbalance."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def main() -> None:
    ensure_dirs()
    X_train, X_test, y_train, y_test, scaler = build_datasets()

    results, curves, fitted = {}, {}, {}

    for name, model in get_models().items():
        print(f"\n[info] training {name} ...")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]  # probability of the fraud class

        metrics = compute_metrics(y_test, y_pred, y_proba)
        print_report(name, y_test, y_pred, metrics)
        plot_confusion_matrix(name, metrics["confusion_matrix"])

        results[name] = metrics
        curves[name] = (y_test, y_proba)
        fitted[name] = model

    plot_roc_curves(curves)

    # Pick the winner by ROC-AUC (robust to the extreme class imbalance).
    best_name = max(results, key=lambda n: results[n][SELECTION_METRIC])
    print(f"\n[info] best model: {best_name} ({SELECTION_METRIC}={results[best_name][SELECTION_METRIC]:.4f})")

    # Persist the model, the scaler and the exact feature order for inference.
    joblib.dump(
        {
            "model": fitted[best_name],
            "model_name": best_name,
            "feature_names": list(X_train.columns),
        },
        BEST_MODEL_PATH,
    )
    joblib.dump(scaler, SCALER_PATH)

    METRICS_PATH.write_text(
        json.dumps({"best_model": best_name, "results": results}, indent=2)
    )
    print(f"[info] saved -> {BEST_MODEL_PATH}, {SCALER_PATH}, {METRICS_PATH}")

if __name__ == "__main__":
    main()
