"""Central configuration for the PhishShield project."""

from pathlib import Path

# Base directory: the project root folder (one level above src/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Data paths
DATASET_DIR = BASE_DIR / "dataset"
RAW_DATASET_PATH = DATASET_DIR / "dataset_phishing.csv"
CLEANED_DATASET_PATH = DATASET_DIR / "cleaned.csv"
TRAIN_DATASET_PATH = DATASET_DIR / "train.csv"
TEST_DATASET_PATH = DATASET_DIR / "test.csv"

# Output directories for models and visual reports
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# App paths
APP_DIR = BASE_DIR / "app"
SCAN_HISTORY_PATH = APP_DIR / "scan_history.csv"

# Column definitions from the project specification
URL_COLUMN = "url"
TARGET_COLUMN = "status"

BASE_FEATURE_COLUMNS = [
    "length_url",
    "length_hostname",
    "ip",
    "nb_dots",
    "nb_hyphens",
    "nb_at",
    "nb_qm",
    "nb_and",
    "nb_or",
]

# Reproducibility settings
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Label encoding mapping (1 = phishing, 0 = legitimate)
LABEL_MAPPING = {
    "legitimate": 0,
    "phishing": 1,
}


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        DATASET_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        APP_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_directories()
    print("Base Directory:", BASE_DIR)
    print("Raw Dataset Path:", RAW_DATASET_PATH)
    print("Raw Dataset Exists:", RAW_DATASET_PATH.exists())
    print("Base Feature Count:", len(BASE_FEATURE_COLUMNS))
    print("Random State:", RANDOM_STATE)
