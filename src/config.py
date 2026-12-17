"""Global paths, date boundaries, and constants for Store Sales forecasting."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Competition timeline
TRAIN_START = "2013-01-01"
TRAIN_END = "2017-08-15"
TEST_START = "2017-08-16"
TEST_END = "2017-08-31"
HORIZON = 16

# Major macroeconomic / exogenous shock event
EARTHQUAKE_DATE = "2016-04-16"

SEED = 42

REQUIRED_RAW_FILES = (
    "train.csv",
    "test.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
    "sample_submission.csv",
)
