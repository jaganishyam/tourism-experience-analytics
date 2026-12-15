"""Central paths and constants shared by the pipeline and the Streamlit app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
LOOKUP_DIR = PROCESSED_DIR / "lookups"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MASTER_CSV = PROCESSED_DIR / "tourism_master.csv"
USER_PROFILES_CSV = PROCESSED_DIR / "user_profiles.csv"
ATTRACTIONS_CSV = PROCESSED_DIR / "attractions.csv"
SQLITE_DB = PROCESSED_DIR / "tourism.db"

CLEANING_REPORT = REPORTS_DIR / "cleaning_report.json"
METRICS_JSON = REPORTS_DIR / "model_metrics.json"
INSIGHTS_JSON = REPORTS_DIR / "insights.json"
SEGMENTS_JSON = REPORTS_DIR / "segments.json"
REPORT_MD = REPORTS_DIR / "Project_Report.md"

REGRESSOR_PATH = MODELS_DIR / "rating_regressor.joblib"
CLASSIFIER_PATH = MODELS_DIR / "visit_mode_classifier.joblib"
ENCODER_PATH = MODELS_DIR / "history_encoder.joblib"
SEGMENTER_PATH = MODELS_DIR / "user_segmenter.joblib"

RANDOM_STATE = 42

# Visit modes used for modelling (the '-' placeholder is dropped during cleaning)
VISIT_MODES = ["Business", "Couples", "Family", "Friends", "Solo"]

# Colour-blind-checked categorical palette, one fixed colour per visit mode
MODE_COLORS = {
    "Business": "#1F5FA8",
    "Couples": "#D1345B",
    "Family": "#E8A317",
    "Friends": "#0F9D8A",
    "Solo": "#7A5AE0",
}

# Indonesia's seasons (all attractions in the dataset are in Bali / Java)
DRY_SEASON_MONTHS = {4, 5, 6, 7, 8, 9, 10}
