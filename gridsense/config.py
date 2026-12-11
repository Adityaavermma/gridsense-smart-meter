"""One place for every setting, so a run is fully reproducible.

Same SEED + same settings = exactly the same dataset, features, model and metrics.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_FILE = RAW_DIR / "smart_meter_15min.csv"
FEATURES_FILE = PROCESSED_DIR / "features.parquet"
MODEL_FILE = MODEL_DIR / "hvac_random_forest.joblib"
METRICS_FILE = REPORTS_DIR / "metrics.json"

SEED = 42

# ---- data generation
START = "2024-01-01 00:00"
END = "2024-12-31 23:45"
FREQ = "15min"                 # one reading every 15 minutes = 96 per day
STEPS_PER_HOUR = 4
STEPS_PER_DAY = 96

# ---- cleaning
MAX_GAP_TO_INTERPOLATE = 4     # fill gaps up to 4 readings (1 hour); longer gaps stay missing

# ---- features
LAGS = [1, 2, 3, 4, 8, 96]     # 15 min, 30 min, 45 min, 1 h, 2 h, 1 day ago
ROLLING_WINDOWS = [4, 16, 96]  # 1 h, 4 h, 24 h
TARGET = "hvac_kw"

# ---- model
TEST_FRACTION = 0.2            # last 20% of the timeline is the test set
RF_PARAMS = dict(
    n_estimators=200,
    min_samples_leaf=3,
    max_features=0.5,
    n_jobs=-1,
    random_state=SEED,
)


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
