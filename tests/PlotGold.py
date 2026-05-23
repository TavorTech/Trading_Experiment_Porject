import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import savgol_filter
from scipy.signal import find_peaks

# ======================================
# PARAMETERS
# ======================================

CSV_PATH = "data.csv"

# smoothing size
# must be odd
SMOOTH_WINDOW = 21
POLY_ORDER = 3

# how much recent history to analyze
LOOKBACK_CANDLES = 258

# minimum prominence for real turning points
PROMINENCE = 3.0

# ======================================
# LOAD DATA
# ======================================

# load csv
# if tab separated use sep='\t'
df = pd.read_csv(CSV_PATH)

# parse time
# works with ISO timestamps like 2022-01-03T01:00:00+02:00
df['time'] = pd.to_datetime(df['time'])

# sort just in case
df = df.sort_values('time')

# use only recent data
if len(df) > LOOKBACK_CANDLES:
    df = df.iloc[-LOOKBACK_CANDLES:]

# signal
prices = df['close'].values

# ======================================
# SMOOTH SIGNAL
# ======================================

smooth = savgol_filter(
    prices,
    window_length=SMOOTH_WINDOW,
    polyorder=POLY_ORDER
)

# ======================================
# DERIVATIVES
# ======================================

# first derivative (slope)
velocity = np.gradient(smooth)

# second derivative (curvature)
acceleration = np.gradient(velocity)


# ======================================
# TURNING POINT DETECTION
# ======================================

# peaks (top turning points)
peaks, peak_props = find_peaks(
    smooth,
    prominence=PROMINENCE
)

# valleys (bottom turning points)
valleys, valley_props = find_peaks(
    -smooth,
    prominence=PROMINENCE
)

# ======================================
# ESTIMATE NEXT TURNING POINT
# ======================================

# Idea:
# If slope is weakening while curvature opposes trend,
# estimate the number of candles until slope reaches zero.

current_slope = velocity[-1]
current_acceleration = acceleration[-1]

prediction_candles = None
predicted_time = None

# avoid divide-by-zero
if abs(current_acceleration) > 1e-8:

    # estimate when slope becomes 0
    # slope + accel * t = 0
    prediction_candles = -current_slope / current_acceleration

    # only future predictions
    if prediction_candles > 0:

        # Convert candle-based prediction to timestamp
        last_time = df['time'].iloc[-1]
        prediction_candles = int(np.ceil(prediction_candles))

        # Account for weekends
        predicted_time = last_time
        for _ in range(prediction_candles):
            predicted_time += pd.Timedelta(hours=1)
            # Skip weekends
            while predicted_time.weekday() in [5, 6]:  # Saturday (5) or Sunday (6)
                predicted_time += pd.Timedelta(days=1)

# ======================================
# OUTPUT
# ======================================

print("\n=== CURRENT STATE ===")
print(f"Current slope: {current_slope:.6f}")
print(f"Current curvature: {current_acceleration:.6f}")

if predicted_time is not None:
    print("\n=== ESTIMATED NEXT TURNING POINT ===")
    print(f"Estimated in: {prediction_candles} candles")
    print(f"Estimated timestamp: {predicted_time}")
else:
    print("\nNo reliable turning point estimate currently.")

# ======================================
# PLOT
# ======================================


plt.figure(figsize=(14, 7))

# raw
plt.plot(df['time'], prices, alpha=0.35, label='Raw Price')

# smoothed
plt.plot(df['time'], smooth, linewidth=2, label='Smoothed')

# peaks
plt.scatter(
    df['time'].iloc[peaks],
    smooth[peaks],
    marker='^',
    s=100,
    label='Peaks'
)

# valleys
plt.scatter(
    df['time'].iloc[valleys],
    smooth[valleys],
    marker='v',
    s=100,
    label='Valleys'
)


# predicted turning point
if predicted_time is not None:

    current_price = smooth[-1]

    plt.axvline(
        predicted_time,
        linestyle='--',
        alpha=0.7,
        label='Predicted Turning Point'
    )

# cosmetics
plt.title('Turning Point Estimation')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.grid(True)

plt.show()