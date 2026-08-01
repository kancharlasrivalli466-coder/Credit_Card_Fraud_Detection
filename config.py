from pathlib import Path

# --- Project paths -----------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_PATH = DATA_DIR / "creditcard.csv"

# --- Artifacts ---------------------------------------------------------------
SCALER_PATH = MODELS_DIR / "scaler.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# --- Modelling constants -----------------------------------------------------
TARGET_COL = "Class"          # 1 = fraud, 0 = legitimate
SCALE_COLS = ["Time", "Amount"]  # V1..V28 are already PCA-scaled
TEST_SIZE = 0.2
RANDOM_STATE = 42
# Model selection metric: with heavily imbalanced fraud data, accuracy is
# misleading, so we rank candidate models by ROC-AUC.
SELECTION_METRIC = "roc_auc"


def ensure_dirs() -> None:
    """Create output folders if they do not exist yet."""
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
