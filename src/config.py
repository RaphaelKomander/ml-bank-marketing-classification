from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR = PROJECT_ROOT / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
UCI_DATASET_ID = 222

# Post-call features unavailable before placing the phone call (strictly excluded)
BANNED_LEAKAGE_COLS = ["duration"]
