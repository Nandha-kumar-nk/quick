from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd

app = FastAPI(title="Sales Forecast API")

class ForecastResponse(BaseModel):
    date: str
    state: str
    forecast: float

@app.get("/", tags=["Health"])
def health_check():
    return {"status": "ok", "message": "Sales Forecast API is running"}

@app.get("/forecast", response_model=list[ForecastResponse], tags=["Forecast"])
def get_forecast(state: str):
    try:
        forecast_df = pd.read_csv("models/forecast_summary.csv")
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Forecast data not available. Please run the training pipeline first.")

    state_forecast = forecast_df[forecast_df["state"] == state]
    if state_forecast.empty:
        raise HTTPException(status_code=404, detail=f"No forecast found for state '{state}'")

    return state_forecast.to_dict(orient="records")
