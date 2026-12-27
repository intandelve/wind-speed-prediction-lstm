
import numpy as np
import torch
import joblib
import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(PROJECT_ROOT / "src"))

from model import WindSpeedLSTM


def get_test_predictions():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load test data
    data = np.load(
        PROJECT_ROOT / "data/processed/lstm_data.npz"
    )

    X_test = torch.tensor(
        data["X_test"],
        dtype=torch.float32
    ).to(device)

    y_test = data["y_test"]

    # Load scaler
    scaler = joblib.load(
        PROJECT_ROOT / "data/processed/scaler.pkl"
    )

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
        predictions = model(X_test).cpu().numpy().flatten()

    # Reverse normalization
    wind_speed_min = scaler.data_min_[2]
    wind_speed_max = scaler.data_max_[2]

    predictions = (
        predictions * (wind_speed_max - wind_speed_min)
        + wind_speed_min
    )

    actual = (
        y_test * (wind_speed_max - wind_speed_min)
        + wind_speed_min
    )

    data.close()

    return actual[:200], predictions[:200]
