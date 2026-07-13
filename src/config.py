"""Project-wide configuration: paths, constants, reproducibility."""
from pathlib import Path

# Project root = parent of src/
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "Crop_recommendation.csv"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

MODEL_PATH = MODEL_DIR / "best_model.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

# Input ranges for the app UI (from the Kaggle dataset's documented ranges)
FEATURE_RANGES = {
    "N":           {"min": 0.0,  "max": 140.0, "default": 50.0,  "step": 1.0,
                    "label": "Nitrogen (N) ratio in soil"},
    "P":           {"min": 5.0,  "max": 145.0, "default": 53.0,  "step": 1.0,
                    "label": "Phosphorus (P) ratio in soil"},
    "K":           {"min": 5.0,  "max": 205.0, "default": 48.0,  "step": 1.0,
                    "label": "Potassium (K) ratio in soil"},
    "temperature": {"min": 8.0,  "max": 44.0,  "default": 25.0,  "step": 0.1,
                    "label": "Temperature (°C)"},
    "humidity":    {"min": 14.0, "max": 100.0, "default": 71.0,  "step": 0.1,
                    "label": "Relative humidity (%)"},
    "ph":          {"min": 3.5,  "max": 10.0,  "default": 6.5,   "step": 0.1,
                    "label": "Soil pH"},
    "rainfall":    {"min": 20.0, "max": 300.0, "default": 103.0, "step": 1.0,
                    "label": "Rainfall (mm)"},
}
