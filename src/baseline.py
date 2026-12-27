
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load test data
data = np.load("data/processed/lstm_data.npz")
scaler = joblib.load("data/processed/scaler.pkl")

X_test = data["X_test"]
y_test = data["y_test"]

# Persistence prediction:
# Use the last observed wind speed as the next prediction
predictions = X_test[:, -1, 2]

# Convert normalized values back to m/s
wind_speed_min = scaler.data_min_[2]
wind_speed_max = scaler.data_max_[2]

predictions = predictions * (wind_speed_max - wind_speed_min) + wind_speed_min
actual = y_test * (wind_speed_max - wind_speed_min) + wind_speed_min

# Evaluation
mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))
r2 = r2_score(actual, predictions)

print("Persistence Baseline Results")
print("----------------------------")
print(f"MAE:  {mae:.4f} m/s")
print(f"RMSE: {rmse:.4f} m/s")
print(f"R2:   {r2:.4f}")

data.close()
