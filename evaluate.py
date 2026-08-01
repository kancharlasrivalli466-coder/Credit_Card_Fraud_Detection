"""Model evaluation helpers: metrics table, confusion matrix and ROC curve."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import FIGURES_DIR


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Return the five headline metrics plus the confusion matrix."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def print_report(name: str, y_true, y_pred, metrics: dict) -> None:
    """Human-readable console summary for one model."""
    print(f"\n=== {name} ===")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"{key:>10}: {metrics[key]:.4f}")
    print("confusion matrix [[TN FP] [FN TP]]:", metrics["confusion_matrix"])
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))


def plot_confusion_matrix(name: str, cm) -> None:
    """Save an annotated confusion-matrix heatmap."""
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Legit", "Fraud"],
        yticklabels=["Legit", "Fraud"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - {name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=120)
    plt.close(fig)


def plot_roc_curves(curves: dict) -> None:
    """Overlay ROC curves for every trained model. `curves` maps name -> (y_true, y_proba)."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, (y_true, y_proba) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, y_proba):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=120)
    plt.close(fig)