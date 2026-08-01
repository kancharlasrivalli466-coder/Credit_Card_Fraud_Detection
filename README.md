# Credit Card Fraud Detection

End-to-end machine learning project that detects fraudulent credit card transactions and serves predictions through a Streamlit web app.

## Folder structure

```text
fraud-detection/
├── app/
│   └── streamlit_app.py       # Streamlit UI (single + batch scoring, insights)
├── data/
│   └── creditcard.csv         # dataset (not committed — download separately)
├── models/
│   ├── best_model.joblib      # winning model + feature order
│   └── scaler.joblib          # fitted StandardScaler
├── reports/
│   ├── figures/               # EDA + evaluation plots (PNG)
│   └── metrics.json           # metrics for every trained model
├── src/
│   ├── config.py              # paths and constants
│   ├── data_preprocessing.py  # load, clean, split, scale
│   ├── eda.py                 # exploratory data analysis
│   ├── evaluate.py            # metrics, confusion matrix, ROC curves
│   ├── train_model.py         # trains models and saves the best one
│   └── predict.py             # inference helpers
├── requirements.txt
└── README.md
```

## Dataset

Kaggle — [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 transactions, 492 frauds (0.172%). Columns: `Time`, `V1`–`V28` (PCA components), `Amount`, `Class` (1 = fraud).

Place the file at `data/creditcard.csv`. If it is missing, the pipeline generates a synthetic dataset with the same schema so everything still runs.

## Setup

```bash
cd fraud-detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python src/eda.py           # exploratory analysis -> reports/figures/
python src/train_model.py   # train + evaluate + save best model
streamlit run app/streamlit_app.py
```

## Pipeline

1. **Preprocessing** — drop duplicates/nulls, stratified 80/20 split, `StandardScaler` on `Time` and `Amount` (fitted on train only to prevent leakage).
2. **EDA** — class balance (log scale), amount distribution by class, correlation heatmap.
3. **Models** — Logistic Regression (`class_weight='balanced'`) and Random Forest (200 trees, `class_weight='balanced_subsample'`).
4. **Evaluation** — Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrix, plus ROC curve overlay.
5. **Selection** — best model by **ROC-AUC** (accuracy is misleading at 0.17% positives), saved with `joblib`.

## Streamlit app

- **Single transaction** — form for `Time`, `Amount` and V1–V28 with a risk verdict and probability.
- **Batch scoring** — upload a CSV, get per-row fraud probabilities and a downloadable scored file.
- **Model insights** — metrics table and all generated figures.
- Adjustable decision threshold: lower it to favour recall (catch more fraud), raise it to reduce false alarms.

## Notes

- Metrics on real data typically land around ROC-AUC 0.97+ for both models, with Random Forest offering better precision and Logistic Regression better recall at the default threshold.
- Retrain whenever the dataset changes; the app loads artifacts from `models/`.
