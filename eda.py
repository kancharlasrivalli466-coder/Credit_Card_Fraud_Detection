"""Exploratory Data Analysis: prints summary stats and saves figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend so this runs on any machine/CI
import matplotlib.pyplot as plt
import seaborn as sns

from config import FIGURES_DIR, TARGET_COL, ensure_dirs
from data_preprocessing import clean_data, load_data

sns.set_theme(style="whitegrid")


def summarise(df) -> None:
    """Print shape, dtypes, missing values and class balance."""
    print("\n=== Dataset overview ===")
    print(f"shape: {df.shape}")
    print(df.describe().T[["mean", "std", "min", "max"]].head(10))
    print("\nMissing values:", int(df.isna().sum().sum()))

    counts = df[TARGET_COL].value_counts()
    fraud_pct = 100 * counts.get(1, 0) / len(df)
    print(f"\nLegitimate: {counts.get(0, 0)}  Fraud: {counts.get(1, 0)} ({fraud_pct:.3f}%)")


def plot_class_balance(df) -> None:
    """Bar chart of the (highly imbalanced) target distribution."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x=TARGET_COL, data=df, ax=ax, palette=["#2563eb", "#dc2626"])
    ax.set_yscale("log")  # log scale, otherwise the fraud bar is invisible
    ax.set_title("Class distribution (log scale)")
    ax.set_xticklabels(["Legitimate", "Fraud"])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_balance.png", dpi=120)
    plt.close(fig)


def plot_amount_distribution(df) -> None:
    """Compare transaction amounts for fraud vs legitimate transactions."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, name, color in [(0, "Legitimate", "#2563eb"), (1, "Fraud", "#dc2626")]:
        subset = df.loc[df[TARGET_COL] == label, "Amount"]
        sns.kdeplot(subset.clip(upper=500), label=name, ax=ax, color=color, fill=True, alpha=0.3)
    ax.set_title("Transaction amount by class (clipped at 500)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "amount_distribution.png", dpi=120)
    plt.close(fig)


def plot_correlation_heatmap(df) -> None:
    """Correlation heatmap across all numeric features."""
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature correlation heatmap")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=120)
    plt.close(fig)


def run_eda() -> None:
    """Run every EDA step and write PNGs to reports/figures/."""
    ensure_dirs()
    df = clean_data(load_data())
    summarise(df)
    plot_class_balance(df)
    plot_amount_distribution(df)
    plot_correlation_heatmap(df)
    print(f"\n[info] figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    run_eda()