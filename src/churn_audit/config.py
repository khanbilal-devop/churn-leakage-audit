"""Paths and constants shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
TRAIN_CSV = DATA_DIR / "churn_train.csv"
HOLDOUT_CSV = DATA_DIR / "churn_holdout.csv"
OUTPUT_DIR = ROOT / "outputs"

LABEL = "churned"
SEED = 0
N_RUNS = 5
MODEL_NAMES = ["logistic_regression", "random_forest",
               "hist_gradient_boosting", "mlp"]
LEAKY_COLUMNS = ["exit_survey_score", "days_since_last_login"]
