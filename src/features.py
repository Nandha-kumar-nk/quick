import pandas as pd

try:
    import holidays
    _HOLIDAYS_AVAILABLE = True
except ImportError:
    holidays = None
    _HOLIDAYS_AVAILABLE = False


def create_lag_features(df: pd.DataFrame, lags=(1, 7, 30)) -> pd.DataFrame:
    """Create lag features for the sales series."""
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby("state")["sales"].shift(lag)
    return df


def create_rolling_features(df: pd.DataFrame, window=7) -> pd.DataFrame:
    """Create rolling mean and rolling std features."""
    df = df.copy()
    df[f"rolling_mean_{window}"] = df.groupby("state")["sales"].shift(1).rolling(window=window, min_periods=1).mean().reset_index(level=0, drop=True)
    df[f"rolling_std_{window}"] = df.groupby("state")["sales"].shift(1).rolling(window=window, min_periods=1).std().reset_index(level=0, drop=True)
    return df


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-based time features."""
    df = df.copy()
    df["day_of_week"] = df["date"].dt.weekday
    df["month"] = df["date"].dt.month
    return df


def create_holiday_features(df: pd.DataFrame, country="IN") -> pd.DataFrame:
    """Add a binary holiday indicator using the holidays library.

    If the holidays package is unavailable, the feature defaults to zero.
    """
    df = df.copy()
    if _HOLIDAYS_AVAILABLE:
        calendar = holidays.CountryHoliday(country)
        df["is_holiday"] = df["date"].isin(calendar).astype(int)
    else:
        df["is_holiday"] = 0
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate the full feature set required by the forecasting models."""
    df = df.copy()
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_time_features(df)
    df = create_holiday_features(df)
    return df
