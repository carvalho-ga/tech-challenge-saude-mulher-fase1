from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
LOCAL_DATASET_PATH = DATA_DIR / "mammographic_masses.csv"

TARGET_COLUMN = "Severity"
DIAGNOSIS_COLUMN = "diagnosis"
POSITIVE_LABEL = 1
NUMERIC_FEATURES = ["Age"]

BIRADS_COLUMN = "BI-RADS"
BIRADS_VALID_RANGE = (0, 6)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


def ensure_dirs() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
