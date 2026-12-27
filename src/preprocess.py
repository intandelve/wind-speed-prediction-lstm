
import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path

# File paths
input_file = Path("data/raw/era5_nanjing_2021_2026.nc")
output_file = Path("data/processed/nanjing_wind_6hourly.csv")

# Create output directory
output_file.parent.mkdir(parents=True, exist_ok=True)

# Load ERA5 dataset
ds = xr.open_dataset(input_file)

# Calculate wind speed at each grid point
wind_speed = np.sqrt(ds["u10"]**2 + ds["v10"]**2)

# Average the 9 grid points
u10_mean = ds["u10"].mean(
    dim=["latitude", "longitude"], skipna=True
)

v10_mean = ds["v10"].mean(
    dim=["latitude", "longitude"], skipna=True
)

ws_mean = wind_speed.mean(
    dim=["latitude", "longitude"], skipna=True
)

# Create a processed dataset
processed = xr.Dataset({
    "u10_mean": u10_mean,
    "v10_mean": v10_mean,
    "wind_speed": ws_mean
})

# Convert to DataFrame
df = processed.to_dataframe().reset_index()

# Keep relevant columns
df = df[["valid_time", "u10_mean", "v10_mean", "wind_speed"]]

# Rename timestamp column
df = df.rename(columns={"valid_time": "timestamp"})

# Save as CSV
df.to_csv(output_file, index=False)

# Display results
print("\nPreprocessing completed!")
print("Dataset shape:", df.shape)
print("\nFirst 5 records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nWind speed statistics:")
print(df["wind_speed"].describe())

print("\nDate range:")
print(df["timestamp"].min(), "to", df["timestamp"].max())

print("\nSaved to:", output_file)

ds.close()


