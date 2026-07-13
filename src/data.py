"""Data loading, validation, and the canonical train/test split.

Every part of the project (training, explanation, evaluation) gets its split
from here, so the test set is identical everywhere — one seed, one split.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, FEATURES, TARGET, TEST_SIZE, RANDOM_STATE


def load_data(path=DATA_PATH, auto_download: bool = True) -> pd.DataFrame:
    """Load the dataset; if missing, fetch it via the Kaggle API first."""
    if not path.exists() and auto_download and path == DATA_PATH:
        from src.download import ensure_dataset
        ensure_dataset()
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Either set up the Kaggle API (see src/download.py docstring) "
            "or download 'Crop Recommendation Dataset' from Kaggle manually "
            "and place Crop_recommendation.csv in the data/ folder."
        )
    df = pd.read_csv(path)

    missing_cols = set(FEATURES + [TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Dataset contains missing values — inspect before training.")
    return df


def split_data(df: pd.DataFrame):
    """Stratified 80/20 split. Returns X_train, X_test, y_train, y_test."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
