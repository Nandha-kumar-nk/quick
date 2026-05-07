import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def build_forecast_frame(dates: pd.DatetimeIndex, state: str, sales: list[float]) -> pd.DataFrame:
    """Create a standard forecast DataFrame for API response."""
    df = pd.DataFrame({"date": dates, "state": state, "forecast": sales})
    return df


def save_forecast(df: pd.DataFrame, output_path: str) -> None:
    """Save forecast output for later serving."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved forecast results to %s", path)
