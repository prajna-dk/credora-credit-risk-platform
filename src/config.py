"""Central configuration: paths, seeds, thresholds. No absolute paths anywhere."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PROCESSED_DIR = ROOT / "datasets" / "processed"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Bureau snapshot date; used to compute customer tenure.
AS_OF_DATE = "2024-06-30"

# Risk-score bands applied to risk_score = round(P(default) * 100).
# PRD suggests 33/66 as a starting point and says to tune against risk appetite.
# With a ~23% portfolio default rate and calibrated probabilities, almost nobody
# scores above 66, so the High band would be empty. 20/40 gives bands whose observed
# default rates are clearly separated (see models/model_card.md).
RISK_BAND_LOW_MAX = 20      # score <= 20  -> Low Risk
RISK_BAND_MEDIUM_MAX = 40   # 21..40       -> Medium Risk ; >40 -> High Risk

# Columns excluded from modelling.
LEAKAGE_COLS = ["approval_status", "approved_amount", "decision_date", "disbursed_flag"]
PII_COLS = ["first_name", "last_name", "email", "phone", "date_of_birth"]
# Protected / proxy attributes kept out of the model (see model card, fairness note).
SENSITIVE_COLS = ["gender", "marital_status", "city", "state"]
TARGET = "loan_default"
