import yaml
from pathlib import Path

import pandas as pd

from src.preprocessing import load_excel_data, preprocess_data, save_processed_data
from src.features import build_features
from src.forecast import save_forecast


def load_config(config_path: str = "config.yaml") -> dict:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main() -> None:
    config = load_config()
    input_file = Path(config["data"]["input_file"])
    processed_path = Path(config["paths"]["processed"]) / "sales_data_processed.csv"
    forecast_path = Path(config["paths"]["models"]) / "forecast_summary.csv"
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    forecast_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        raise FileNotFoundError(f"Excel dataset not found at {input_file}. Please place the file in the project root or update config.yaml.")

    print("Loading dataset:", input_file)
    raw_df = load_excel_data(str(input_file))
    processed_df = preprocess_data(
        raw_df,
        date_col=config["data"]["date_col"],
        state_col=config["data"]["state_col"],
        target_col=config["data"]["target_col"],
    )
    save_processed_data(processed_df, str(processed_path))

    print("Building features and saving sample data...")
    feature_df = build_features(processed_df)
    feature_df.head(5).to_csv(Path(config["paths"]["processed"]) / "sales_features_sample.csv", index=False)

    print("Generating baseline 56-day forecasts for each state")
    forecasts = []
    horizon = config["model"]["forecast_horizon"]
    for state_name, state_df in processed_df.groupby("state", sort=False):
        last_sales = state_df["sales"].tail(7).mean()
        future_dates = pd.date_range(start=pd.Timestamp.today(), periods=horizon, freq="D")
        forecasts.append(pd.DataFrame({"date": future_dates, "state": state_name, "forecast": last_sales}))

    forecast_df = pd.concat(forecasts, ignore_index=True)
    save_forecast(forecast_df, str(forecast_path))
    print("Pipeline completed successfully.")
    print("Processed data saved to:", processed_path)
    print("Forecast data saved to:", forecast_path)


if __name__ == "__main__":
    main()
