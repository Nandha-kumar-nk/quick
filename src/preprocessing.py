import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def load_excel_data(file_path: str) -> pd.DataFrame:
    """Load sales data from an Excel file."""
    path = Path(file_path)
    logger.info("Loading data from %s", path)
    df = pd.read_excel(path)
    return df


def preprocess_data(df: pd.DataFrame, date_col: str = "date", state_col: str = "state", target_col: str = "sales") -> pd.DataFrame:
    """Clean and prepare raw sales data.

    This will parse dates, sort by state and date, fill missing date rows per state,
    and interpolate missing sales values.
    """
    df = df.copy()
    logger.info("Starting preprocessing")

    # Standardize column names
    df = df.rename(columns={date_col: "date", state_col: "state", target_col: "sales"})
    df["date"] = pd.to_datetime(df["date"])

    # Sort by state and date so time series operations are stable
    df = df.sort_values(["state", "date"]).reset_index(drop=True)

    # Create complete date index for each state and fill missing days
    full_records = []
    for state_name, state_df in df.groupby("state", sort=False):
        state_df = state_df.set_index("date").asfreq("D")
        state_df["state"] = state_name
        full_records.append(state_df)

    full_df = pd.concat(full_records).reset_index()
    logger.info("Generated full daily range for each state")

    # Interpolate missing sales values and keep forward/backward fill if needed
    full_df["sales"] = full_df["sales"].astype(float)
    full_df["sales"] = full_df.groupby("state")["sales"].transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
    full_df["sales"] = full_df.groupby("state")["sales"].transform(lambda s: s.fillna(method="ffill").fillna(method="bfill"))

    missing_after = full_df["sales"].isna().sum()
    if missing_after > 0:
        logger.warning("%s sales values remain missing after interpolation", missing_after)

    logger.info("Preprocessing completed")
    return full_df


def save_processed_data(df: pd.DataFrame, output_path: str) -> None:
    """Save the processed dataframe to a CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved processed data to %s", path)
