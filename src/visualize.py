
import pandas as pd
import matplotlib.pyplot as plt

# Load processed dataset
df = pd.read_csv("data/processed/nanjing_wind_6hourly.csv")

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Plot wind speed over time
plt.figure(figsize=(14, 5))
plt.plot(df["timestamp"], df["wind_speed"])

plt.title("Wind Speed in Nanjing (2021–2026)")
plt.xlabel("Date")
plt.ylabel("Wind Speed (m/s)")
plt.grid(True)
plt.tight_layout()

plt.savefig("data/processed/wind_speed_over_time.png", dpi=300)
plt.show()


# Wind speed distribution
plt.figure(figsize=(8, 5))
plt.hist(df["wind_speed"], bins=30, edgecolor="black")

plt.title("Wind Speed Distribution in Nanjing")
plt.xlabel("Wind Speed (m/s)")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig("data/processed/wind_speed_distribution.png", dpi=300)
plt.close()


# Monthly average wind speed
df["month"] = df["timestamp"].dt.month

monthly_avg = df.groupby("month")["wind_speed"].mean()

plt.figure(figsize=(9, 5))
plt.plot(monthly_avg.index, monthly_avg.values, marker="o")

plt.title("Average Wind Speed by Month")
plt.xlabel("Month")
plt.ylabel("Average Wind Speed (m/s)")
plt.xticks(range(1, 13))
plt.grid(True)
plt.tight_layout()

plt.savefig("data/processed/monthly_average_wind_speed.png", dpi=300)
plt.close()

print("\nMonthly average wind speed:")
print(monthly_avg)
