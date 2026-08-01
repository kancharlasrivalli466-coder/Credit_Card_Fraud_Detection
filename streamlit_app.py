"""Streamlit front-end for the credit card fraud detection model.

Run from the project root:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make src/ importable when Streamlit runs from the project root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import FIGURES_DIR, METRICS_PATH, TARGET_COL  # noqa: E402
from predict import load_artifacts, predict  # noqa: E402

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

# --- Styling -----------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1150px;}
      .hero {background: linear-gradient(120deg,#0f172a 0%,#1e3a8a 100%);
             padding: 1.6rem 1.9rem; border-radius: 16px; color: #f8fafc;
             margin-bottom: 1.4rem;}
      .hero h1 {margin: 0; font-size: 1.9rem; letter-spacing: -.02em;}
      .hero p {margin: .45rem 0 0; opacity: .82; font-size: .95rem;}
      .verdict {padding: 1.1rem 1.3rem; border-radius: 14px; font-weight: 600;
                font-size: 1.15rem; margin-top: .6rem;}
      .fraud {background: #fef2f2; color: #991b1b; border: 1px solid #fecaca;}
      .legit {background: #f0fdf4; color: #166534; border: 1px solid #bbf7d0;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🛡️ Credit Card Fraud Detection</h1>
      <p>Machine learning scoring for card transactions — Logistic Regression vs Random Forest.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_artifacts():
    """Load model + scaler once per session."""
    return load_artifacts()


try:
    bundle, _scaler = get_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

FEATURES = bundle["feature_names"]

# --- Sidebar -----------------------------------------------------------------
with st.sidebar:
    st.subheader("Model")
    st.success(f"Active: **{bundle['model_name']}**")
    threshold = st.slider(
        "Fraud decision threshold",
        0.05, 0.95, 0.50, 0.05,
        help="Lower catches more fraud (higher recall), at the cost of more false alarms.",
    )
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())["results"][bundle["model_name"]]
        st.markdown("**Test-set performance**")
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        st.metric("Recall", f"{metrics['recall']:.4f}")
        st.metric("Precision", f"{metrics['precision']:.4f}")
        st.metric("F1-score", f"{metrics['f1']:.4f}")

tab_single, tab_batch, tab_insights = st.tabs(
    ["🔍 Single transaction", "📁 Batch scoring", "📊 Model insights"]
)

# --- Single transaction ------------------------------------------------------
with tab_single:
    st.caption("Enter transaction details. V1–V28 are the PCA components from the dataset.")
    with st.form("single_txn"):
        c1, c2 = st.columns(2)
        time_val = c1.number_input("Time (seconds since first transaction)", value=40000.0, step=100.0)
        amount_val = c2.number_input("Amount", value=88.35, step=1.0, min_value=0.0)

        with st.expander("PCA components V1–V28", expanded=False):
            v_values, cols = {}, st.columns(4)
            for i in range(1, 29):
                v_values[f"V{i}"] = cols[(i - 1) % 4].number_input(
                    f"V{i}", value=0.0, step=0.1, format="%.4f", key=f"v{i}"
                )
        submitted = st.form_submit_button("Analyse transaction", type="primary", use_container_width=True)

    if submitted:
        row = {"Time": time_val, "Amount": amount_val, **v_values}
        labels, proba = predict(pd.DataFrame([row]), threshold=threshold)
        score = float(proba[0])

        if labels[0] == 1:
            st.markdown(
                f'<div class="verdict fraud">⚠️ Fraudulent transaction — '
                f'fraud probability {score:.2%}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="verdict legit">✅ Legitimate transaction — '
                f'fraud probability {score:.2%}</div>',
                unsafe_allow_html=True,
            )
        st.progress(min(score, 1.0), text=f"Risk score {score:.2%} (threshold {threshold:.0%})")

# --- Batch scoring -----------------------------------------------------------
with tab_batch:
    st.caption("Upload a CSV with the same columns as creditcard.csv (the Class column is optional).")
    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        raw = pd.read_csv(upload)
        st.write(f"Loaded **{len(raw):,}** rows.")
        try:
            labels, proba = predict(raw, threshold=threshold)
        except ValueError as exc:
            st.error(str(exc))
        else:
            out = raw.copy()
            out["fraud_probability"] = proba.round(6)
            out["prediction"] = ["Fraud" if v else "Legitimate" for v in labels]

            m1, m2, m3 = st.columns(3)
            m1.metric("Transactions", f"{len(out):,}")
            m2.metric("Flagged as fraud", f"{int(labels.sum()):,}")
            m3.metric("Flag rate", f"{labels.mean():.2%}")

            st.dataframe(
                out.sort_values("fraud_probability", ascending=False).head(200),
                use_container_width=True,
            )
            st.download_button(
                "Download scored CSV",
                out.to_csv(index=False).encode(),
                file_name="scored_transactions.csv",
                mime="text/csv",
            )
            if TARGET_COL in raw.columns:
                hits = int(((labels == 1) & (raw[TARGET_COL] == 1)).sum())
                st.info(f"Ground truth present: caught {hits} of {int(raw[TARGET_COL].sum())} known frauds.")

# --- Model insights ----------------------------------------------------------
with tab_insights:
    if METRICS_PATH.exists():
        results = json.loads(METRICS_PATH.read_text())["results"]
        table = pd.DataFrame(results).T.drop(columns=["confusion_matrix"])
        st.dataframe(table.style.format("{:.4f}"), use_container_width=True)
    else:
        st.info("Run `python src/train_model.py` to generate evaluation metrics.")

    figs = [
        ("ROC curves", "roc_curves.png"),
        ("Class balance", "class_balance.png"),
        ("Amount distribution", "amount_distribution.png"),
        ("Correlation heatmap", "correlation_heatmap.png"),
    ]
    cols = st.columns(2)
    for idx, (caption, filename) in enumerate(figs):
        path = FIGURES_DIR / filename
        if path.exists():
            cols[idx % 2].image(str(path), caption=caption, use_container_width=True)
