import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("data.csv")

# Convert datetime column to actual datetime objects
df["datetime"] = pd.to_datetime(df["datetime"])

# Sort by time (important)
df = df.sort_values("datetime")

# Keep only the last 2 weeks
last_time = df["datetime"].max()
two_weeks_ago = last_time - pd.Timedelta(weeks=4)

df_last_2_weeks = df[df["datetime"] >= two_weeks_ago]

# Plot closing price
plt.figure(figsize=(12, 6))
plt.plot(df_last_2_weeks["datetime"], df_last_2_weeks["close"])

plt.title("Last 2 Weeks - Close Price")
plt.xlabel("Datetime")
plt.ylabel("Close Price")
plt.grid(True)

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()