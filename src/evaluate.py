import numpy as np
import torch
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from model import WindSpeedLSTM

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load test data
data = np.load("data/processed/lstm_data.npz")

X_test = torch.tensor(data["X_test"], dtype=torch.float32).to(device)
y_test = data["y_test"]

# Load scaler
scaler = joblib.load("data/processed/scaler.pkl")

# Load trained model
model = WindSpeedLSTM().to(device)
model.load_state_dict(
    torch.load("models/best_lstm.pth", map_location=device)
)
model.eval()

# Predict
with torch.no_grad():
    predictions = model(X_test).cpu().numpy().flatten()

# Reverse normalization for wind speed
wind_speed_min = scaler.data_min_[2]
wind_speed_max = scaler.data_max_[2]

predictions = predictions * (wind_speed_max - wind_speed_min) + wind_speed_min
actual = y_test * (wind_speed_max - wind_speed_min) + wind_speed_min

# Calculate metrics
mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))
r2 = r2_score(actual, predictions)

# Save metrics for Streamlit dashboard
import pandas as pd

metrics_df = pd.DataFrame([{
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

metrics_df.to_csv(
    "data/processed/model_metrics.csv",
    index=False
)

print("Model metrics saved to data/processed/model_metrics.csv")



import matplotlib.pyplot as plt

# Plot the first 200 test predictions
plt.figure(figsize=(14, 5))

plt.plot(actual[:200], label="Actual Wind Speed")
plt.plot(predictions[:200], label="Predicted Wind Speed")

plt.title("LSTM Wind Speed Prediction (Test Set)")
plt.xlabel("Time Step (6-hour intervals)")
plt.ylabel("Wind Speed (m/s)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/processed/lstm_prediction.png",
    dpi=300
)
plt.close()

print("\nPrediction plot saved to data/processed/lstm_prediction.png")
