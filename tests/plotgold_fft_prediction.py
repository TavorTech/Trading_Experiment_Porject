import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from filterpy.kalman import KalmanFilter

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
LOOKBACK_CANDLES = 512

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
df['time'] = pd.to_datetime(df['time'], utc=True)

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

#smooth = savgol_filter(
#    prices,
#    window_length=SMOOTH_WINDOW,
#    polyorder=POLY_ORDER
#)
def kalman_smooth(data):
    """Apply Kalman filter to smooth the data."""
    kf = KalmanFilter(dim_x=2, dim_z=1)  # 2 state variables, 1 measurement
    kf.x = np.array([data[0], 0])  # Initial state: [position, velocity]
    kf.F = np.array([[1, 1], [0, 1]])  # State transition matrix
    kf.H = np.array([[1, 0]])  # Measurement function
    kf.P *= 1000  # Covariance matrix
    kf.R = 5  # Measurement noise
    kf.Q = np.array([[1, 0], [0, 1]])  # Process noise

    smoothed_data = []
    for z in data:
        kf.predict()
        kf.update(z)
        smoothed_data.append(kf.x[0])  # Append the position (smoothed value)

    return np.array(smoothed_data)

# Apply Kalman filter to smooth the price data
smooth = kalman_smooth(prices)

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
# MULTI-TIMEFRAME TREND ANALYSIS
# ======================================

# Set 'time' as the index for resampling
df = df.set_index('time')
# Resample data to daily and weekly timeframes
df['daily_close'] = df['close'].resample('D').last()
df['weekly_close'] = df['close'].resample('W').last()

# Reset the index after resampling if needed
df = df.reset_index()

# Calculate daily and weekly trends using a simple moving average (SMA)
DAILY_SMA_WINDOW = 7  # 7-day SMA for daily trend
WEEKLY_SMA_WINDOW = 4  # 4-week SMA for weekly trend

df['daily_sma'] = df['daily_close'].rolling(window=DAILY_SMA_WINDOW).mean()
df['weekly_sma'] = df['weekly_close'].rolling(window=WEEKLY_SMA_WINDOW).mean()

# Determine daily and weekly trends
daily_trend = df['daily_close'] > df['daily_sma']
weekly_trend = df['weekly_close'] > df['weekly_sma']

# ======================================
# CONFIRM REVERSALS WITH MULTI-TIMEFRAME TRENDS
# ======================================

# Align trends with hourly data
df['daily_trend'] = df['daily_close'] > df['daily_sma']
df['weekly_trend'] = df['weekly_close'] > df['weekly_sma']

# Check if hourly reversals align with daily and weekly trends
confirmed_peaks = []
confirmed_valleys = []

for peak in peaks:
    if peak < len(df):  # Ensure index is within bounds
        if df['daily_trend'].iloc[peak] and df['weekly_trend'].iloc[peak]:  # Uptrend confirmation
            confirmed_peaks.append(peak)

for valley in valleys:
    if valley < len(df):  # Ensure index is within bounds
        if not df['daily_trend'].iloc[valley] and not df['weekly_trend'].iloc[valley]:  # Downtrend confirmation
            confirmed_valleys.append(valley)

# ======================================
# FFT CYCLE EXTRACTION
# ======================================

# Perform FFT on the smoothed price data
fft_result = np.fft.fft(smooth)
frequencies = np.fft.fftfreq(len(smooth))

# Get the magnitude of the FFT result
fft_magnitude = np.abs(fft_result)

# Identify the dominant frequency (ignoring the zero frequency)
dominant_frequency_index = np.argmax(fft_magnitude[1:]) + 1  # Skip the zero frequency
dominant_frequency = frequencies[dominant_frequency_index]

# Calculate the dominant cycle length in candles
dominant_cycle_length = int(1 / dominant_frequency) if dominant_frequency != 0 else None

print("\n=== FFT CYCLE EXTRACTION ===")
print(f"Dominant Frequency: {dominant_frequency:.6f}")
print(f"Dominant Cycle Length: {dominant_cycle_length} candles")

# ======================================
# PREDICT NEXT TURNING POINT USING FFT
# ======================================

# Use the dominant cycle length to predict the next turning point
fft_next_turn_event = None
fft_next_turn_candles = None

if dominant_cycle_length:
    fft_next_turn_candles = dominant_cycle_length // 2  # Half-cycle for the next turning point
    fft_next_turn_event = 'Peak' if current_slope > 0 else 'Valley'

    # Convert FFT-based prediction to time while skipping weekends
    fft_predicted_time = df['time'].iloc[-1]
    for _ in range(fft_next_turn_candles):
        fft_predicted_time += pd.Timedelta(hours=1)
        while fft_predicted_time.weekday() in [5, 6]:  # Skip weekends
            fft_predicted_time += pd.Timedelta(days=1)

    print(f"\nPredicted {fft_next_turn_event} (FFT) at: {fft_predicted_time}")

# ======================================
# COMBINE FFT WITH MULTI-TIMEFRAME TRENDS
# ======================================

# Validate FFT-based prediction with multi-timeframe trends
if fft_next_turn_event and fft_next_turn_candles:
    if fft_next_turn_event == 'Peak' and df['daily_trend'].iloc[-1] and df['weekly_trend'].iloc[-1]:
        print(f"FFT Predicted Peak aligns with multi-timeframe uptrend.")
    elif fft_next_turn_event == 'Valley' and not df['daily_trend'].iloc[-1] and not df['weekly_trend'].iloc[-1]:
        print(f"FFT Predicted Valley aligns with multi-timeframe downtrend.")
    else:
        print(f"FFT Predicted {fft_next_turn_event} does not align with multi-timeframe trends.")

# ======================================
# PLOT FFT RESULTS AND PREDICTIONS
# ======================================

plt.figure(figsize=(14, 7))

# Plot the FFT magnitude spectrum
plt.subplot(2, 1, 1)
plt.plot(frequencies[1:], fft_magnitude[1:], label='FFT Magnitude')
plt.axvline(dominant_frequency, color='red', linestyle='--', label='Dominant Frequency')
plt.title('FFT Magnitude Spectrum')
plt.xlabel('Frequency')
plt.ylabel('Magnitude')
plt.legend()
plt.grid(True)

# Plot the price data with FFT-based prediction
plt.subplot(2, 1, 2)
plt.plot(df['time'], prices, alpha=0.35, label='Raw Price')
plt.plot(df['time'], smooth, linewidth=2, label='Smoothed')

# FFT predicted turning point
if fft_next_turn_event and fft_next_turn_candles:
    plt.scatter(
        [fft_predicted_time],
        [smooth[-1] + current_slope * fft_next_turn_candles],
        color='purple',
        label=f'FFT Predicted {fft_next_turn_event}'
    )

plt.title('Price Data with FFT Prediction')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()