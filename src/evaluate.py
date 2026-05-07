import numpy as np
import pandas as pd


def evaluate_forecasts(actual: pd.Series, predicted: pd.Series) -> dict:
    """Compute MAE and RMSE for forecasted values."""
    actual = actual.astype(float)
    predicted = predicted.astype(float)
    errors = actual - predicted
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(np.square(errors)))
    return {"mae": mae, "rmse": rmse}


def compare_models(results: list[dict]) -> pd.DataFrame:
    """Build a summary table comparing candidate models."""
    return pd.DataFrame(results)
