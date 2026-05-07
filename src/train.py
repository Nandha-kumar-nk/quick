import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def time_series_train_test_split(df: pd.DataFrame, train_ratio: float = 0.8, date_col: str = "date") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into train and validation sets using time order."""
    df = df.sort_values(date_col)
    split_index = int(len(df) * train_ratio)
    train = df.iloc[:split_index].copy()
    valid = df.iloc[split_index:].copy()
    logger.info("Split into %s train rows and %s validation rows", len(train), len(valid))
    return train, valid


def save_model(model, model_path: str) -> None:
    """Persist a trained model to disk."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved model to %s", path)


def load_model(model_path: str):
    """Load a persisted model from disk."""
    path = Path(model_path)
    return joblib.load(path)
