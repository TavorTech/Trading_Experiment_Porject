import yfinance as yf
import pandas as pd
import numpy as np
import pywt
from filterpy.kalman import KalmanFilter
from datetime import datetime
import tkinter as tk
import pytz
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
PROMINENCE = 5.0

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
# ======================================
# KALMAN FILTER SMOOTHING
# ======================================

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

# # peaks (top turning points)
# peaks, peak_props = find_peaks(
#     smooth,
#     prominence=PROMINENCE
# )

# # valleys (bottom turning points)
# valleys, valley_props = find_peaks(
#     -smooth,
#     prominence=PROMINENCE
# )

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

# for peak in peaks:
#     if peak < len(df):  # Ensure index is within bounds
#         if df['daily_trend'].iloc[peak] and df['weekly_trend'].iloc[peak]:  # Uptrend confirmation
#             confirmed_peaks.append(peak)

# for valley in valleys:
#     if valley < len(df):  # Ensure index is within bounds
#         if not df['daily_trend'].iloc[valley] and not df['weekly_trend'].iloc[valley]:  # Downtrend confirmation
#             confirmed_valleys.append(valley)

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

fft_next_turn_event = None
fft_next_turn_candles = None
fft_predicted_time = None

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
# WAVELET CYCLE EXTRACTION
# ======================================

# Define the wavelet and scales
wavelet = 'cmor1.5-1.0'  # Complex Morlet wavelet
scales = np.arange(1, 128)  # Range of scales to analyze

# Perform the Continuous Wavelet Transform (CWT)
coefficients, frequencies = pywt.cwt(smooth, scales, wavelet, sampling_period=1)

# Calculate the wavelet power spectrum
power = np.abs(coefficients) ** 2

# Find the dominant scale (cycle length)
average_power = power.mean(axis=1)  # Average power across time for each scale
dominant_scale_index = np.argmax(average_power)  # Index of the dominant scale
dominant_scale = scales[dominant_scale_index]  # Dominant scale (cycle length in candles)

print("\n=== WAVELET CYCLE EXTRACTION ===")
print(f"Dominant Scale (Cycle Length): {dominant_scale} candles")

# ======================================
# PREDICT NEXT TURNING POINT USING WAVELETS
# ======================================

# Use the dominant scale to predict the next turning point
wavelet_next_turn_event = None
wavelet_next_turn_candles = None

if dominant_scale:
    wavelet_next_turn_candles = int(dominant_scale // 2)  # Half-cycle for the next turning point
    wavelet_next_turn_event = 'Peak' if current_slope > 0 else 'Valley'

    # Convert wavelet-based prediction to time while skipping weekends
    wavelet_predicted_time = df['time'].iloc[-1]
    for _ in range(wavelet_next_turn_candles):
        wavelet_predicted_time += pd.Timedelta(hours=1)
        while wavelet_predicted_time.weekday() in [5, 6]:  # Skip weekends
            wavelet_predicted_time += pd.Timedelta(days=1)

    print(f"\nPredicted {wavelet_next_turn_event} (Wavelet) at: {wavelet_predicted_time}")

# ======================================
# COMBINE WAVELETS WITH MULTI-TIMEFRAME TRENDS
# ======================================

# Validate wavelet-based prediction with multi-timeframe trends
if wavelet_next_turn_event and wavelet_next_turn_candles:
    if wavelet_next_turn_event == 'Peak' and df['daily_trend'].iloc[-1] and df['weekly_trend'].iloc[-1]:
        print(f"Wavelet Predicted Peak aligns with multi-timeframe uptrend.")
    elif wavelet_next_turn_event == 'Valley' and not df['daily_trend'].iloc[-1] and not df['weekly_trend'].iloc[-1]:
        print(f"Wavelet Predicted Valley aligns with multi-timeframe downtrend.")
    else:
        print(f"Wavelet Predicted {wavelet_next_turn_event} does not align with multi-timeframe trends.")


# ======================================
# PLOT WAVELET AND FFT RESULTS AND PREDICTIONS
# ======================================

# plt.figure(figsize=(14, 7))

# # Plot the wavelet power spectrum
# plt.subplot(2, 1, 1)
# plt.contourf(np.arange(len(smooth)), scales, power, cmap='viridis')
# plt.axhline(dominant_scale, color='red', linestyle='--', label='Dominant Scale')
# plt.title('Wavelet Power Spectrum')
# plt.xlabel('Time (Candles)')
# plt.ylabel('Scale (Cycle Length)')
# plt.legend()
# plt.colorbar(label='Power')
# plt.grid(True)

# # Plot the price data with wavelet and FFT-based predictions
# plt.subplot(2, 1, 2)
# plt.plot(df['time'], prices, alpha=0.35, label='Raw Price')
# plt.plot(df['time'], smooth, linewidth=2, label='Smoothed')

israel_tz = pytz.timezone("Asia/Jerusalem")

fft_predicted_time_israel = fft_predicted_time.tz_convert(israel_tz)
# FFT Prediction String
fft_prediction_string = None
if fft_next_turn_event and fft_next_turn_candles:
    fft_predicted_value = smooth[-1] + current_slope * fft_next_turn_candles
    fft_prediction_string = (
        f"FFT Predicted {fft_next_turn_event}: Value = {fft_predicted_value:.2f}, "
        f"Time = {fft_predicted_time_israel}"
    )
    print(fft_prediction_string)

# Wavelet Prediction String

wavelet_predicted_time_israel = wavelet_predicted_time.tz_convert(israel_tz)

# Update the prediction string to include the converted time
wavelet_prediction_string = None
if wavelet_next_turn_event and wavelet_next_turn_candles:
    wavelet_predicted_value = smooth[-1] + current_slope * wavelet_next_turn_candles
    wavelet_prediction_string = (
        f"Wavelet Predicted {wavelet_next_turn_event}: Value = {wavelet_predicted_value:.2f}, "
        f"Time = {wavelet_predicted_time_israel}"
    )
    print(wavelet_prediction_string)

# plt.title('Price Data with Wavelet and FFT Predictions')
# plt.xlabel('Time')
# plt.ylabel('Price')
# plt.legend()
# plt.grid(True)

# plt.tight_layout()
# plt.show()
output_text = f"Last Update: {datetime.now().strftime('%H:%M')}\n"
if wavelet_prediction_string:
    output_text += wavelet_prediction_string
else:
    output_text += "No prediction available."

with open("predictions.txt", "w") as f: # "w" mode deletes previous content
    f.write(output_text)