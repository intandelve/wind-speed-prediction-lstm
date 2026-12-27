import pandas as pd

df = pd.read_csv("data/processed/nanjing_wind_6hourly.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Check duplicate timestamps
print("Duplicate timestamps:", df["timestamp"].duplicated().sum())

# Check time intervals
intervals = df["timestamp"].diff().dropna()

print("\nTime interval counts:")
print(intervals.value_counts())

# Check missing intervals
expected_interval = pd.Timedelta(hours=6)
missing_intervals = (intervals != expected_interval).sum()

print("\nUnexpected time intervals:", missing_intervals)