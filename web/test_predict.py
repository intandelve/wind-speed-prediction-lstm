from predict import predict_next_wind_speed

prediction, forecast_time = predict_next_wind_speed()

print(f"Predicted wind speed: {prediction:.3f} m/s")
print(f"Forecast time: {forecast_time}")