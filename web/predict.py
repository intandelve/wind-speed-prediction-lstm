
import numpy as np
import pandas as pd
import torch
import joblib
import sys
from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Allow importing model from src
sys.path.append(str(PROJECT_ROOT / "src"))

from model import WindSpeedLSTM


def predict_next_wind_speed():

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load latest processed data
    df = pd.read_csv(
        PROJECT_ROOT / "data/processed/nanjing_wind_6hourly.csv"
    )

    # Get the latest 28 observations
    features = df[
        ["u10_mean", "v10_mean", "wind_speed"]
    ].values[-28:]

    # Load scaler
    scaler = joblib.load(
        PROJECT_ROOT / "data/processed/scaler.pkl"
    )

    # Normalize input
    features_scaled = scaler.transform(features)

    # Convert to tensor
    X = torch.tensor(
        features_scaled,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    # Load trained model
    model = WindSpeedLSTM().to(device)

    model.load_state_dict(
        torch.load(
            PROJECT_ROOT / "models/best_lstm.pth",
            map_location=device
        )
    )

    model.eval()

    # Predict
    with torch.no_grad():
        prediction = model(X).cpu().numpy()[0, 0]

    # Reverse normalization
    wind_speed_min = scaler.data_min_[2]
    wind_speed_max = scaler.data_max_[2]

    prediction = (
        prediction * (wind_speed_max - wind_speed_min)
        + wind_speed_min
    )

    # Calculate forecast timestamp
    last_timestamp = pd.to_datetime(
        df["timestamp"].iloc[-1]
    )

    forecast_timestamp = last_timestamp + pd.Timedelta(hours=6)

    # Return prediction and forecast time
    return float(prediction), forecast_timestamp
