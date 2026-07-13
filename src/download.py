"""Automatic dataset download via the Kaggle API (kagglehub).

One-time setup (on YOUR machine — never share or commit the key):
  1. kaggle.com -> your profile -> Settings -> API -> "Create New Token"
     (downloads kaggle.json containing your username + key)
  2. Put it at:
        Linux/Mac:  ~/.kaggle/kaggle.json      (then: chmod 600 ~/.kaggle/kaggle.json)
        Windows:    C:\\Users\\<you>\\.kaggle\\kaggle.json
     — or instead set env vars KAGGLE_USERNAME and KAGGLE_KEY.

Then the dataset downloads automatically on first `python -m src.train`,
or run this module directly:
    python -m src.download
"""
import shutil
from pathlib import Path

from src.config import DATA_PATH

DATASET = "atharvaingle/crop-recommendation-dataset"
CSV_NAME = "Crop_recommendation.csv"

SETUP_HELP = (
    "Kaggle API setup:\n"
    "  1. kaggle.com -> Settings -> API -> 'Create New Token' (gives kaggle.json)\n"
    "  2. Place it at ~/.kaggle/kaggle.json  (Windows: C:\\Users\\<you>\\.kaggle\\)\n"
    "     Linux/Mac: chmod 600 ~/.kaggle/kaggle.json\n"
    "     (or set KAGGLE_USERNAME and KAGGLE_KEY environment variables)\n"
    "  3. Re-run. NEVER commit kaggle.json to git (it is in .gitignore).\n"
    "Manual fallback: download the dataset from Kaggle in the browser and place\n"
    f"{CSV_NAME} into the data/ folder."
)


def ensure_dataset(force: bool = False) -> Path:
    """Make sure data/Crop_recommendation.csv exists; download it if not."""
    if DATA_PATH.exists() and not force:
        print(f"Dataset already present: {DATA_PATH}")
        return DATA_PATH

    try:
        import kagglehub
    except ImportError as e:
        raise ImportError(
            "kagglehub is not installed. Run: pip install -r requirements.txt"
        ) from e

    print(f"Downloading '{DATASET}' from Kaggle…")
    try:
        cache_dir = Path(kagglehub.dataset_download(DATASET))
    except Exception as e:
        raise RuntimeError(
            f"Kaggle download failed: {e}\n\n{SETUP_HELP}"
        ) from e

    matches = list(cache_dir.rglob(CSV_NAME)) or list(cache_dir.rglob("*.csv"))
    if not matches:
        raise FileNotFoundError(f"No CSV found inside downloaded dataset at {cache_dir}")

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(matches[0], DATA_PATH)
    print(f"Dataset ready -> {DATA_PATH}")
    return DATA_PATH


if __name__ == "__main__":
    ensure_dataset()
