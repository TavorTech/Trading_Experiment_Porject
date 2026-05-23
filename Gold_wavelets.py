import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pywt
from filterpy.kalman import KalmanFilter
import pytz
import os

from scipy.signal import savgol_filter
from scipy.signal import find_peaks

# ======================================
# PARAMETERS
# ======================================

CSV_PATH = "data.csv"

# smoothing size
# must be odd
SMOOTH_WINDOW_WAVELET = 11
POLY_ORDER_WAVELET = 2
LOOKBACK_CANDLES = 128 #TODO: maybe saparate lookback for wavelet/fft?
#window=21, poly=3

SMOOTH_WINDOW_FFT = 21
POLY_ORDER_FFT = 3


# how much recent history to analyze

#hourly 128-256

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
df['time'] = pd.to_datetime(df['datetime'], utc=True)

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
    kf.R = 20  # Measurement noise #TODO: PLAY
    kf.Q = np.array([[0.01, 0], [0, 0.01]])  # Process noise #TODO: PLAY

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
velocity = savgol_filter(
    smooth,
    window_length=11, #TODO: PLAY
    polyorder=3,    #TODO: PLAY
    deriv=1
)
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

def get_future_trading_time(start_time, candle_offset):
    """
    Return the Timestamp that is `candle_offset` market-hours after (including) start_time.
    Skips weekend market closure (Fri 22:00 UTC -> Sun 22:00 UTC).
    """
    if candle_offset is None or candle_offset < 0:
        return None

    start = pd.Timestamp(start_time)  # preserve tzinfo if present
    valid = []
    cur = start
    # safety cap to avoid infinite loops on bad inputs
    max_iter = int(max(1000, candle_offset * 10 + 100))
    it = 0

    while len(valid) <= candle_offset and it < max_iter:
        # closed periods:
        # - Friday (4) after 22:00 UTC
        # - all Saturday (5)
        # - Sunday (6) before 22:00 UTC
        if not ((cur.weekday() == 4 and cur.hour >= 22) or
                (cur.weekday() == 5) or
                (cur.weekday() == 6 and cur.hour < 22)):
            valid.append(cur)
        cur = cur + pd.Timedelta(hours=1)
        it += 1

    if len(valid) <= candle_offset:
        # fallback: naive linear mapping if we couldn't generate enough valid hours
        return start + pd.Timedelta(hours=candle_offset)
    return valid[candle_offset]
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

x = np.arange(len(smooth))
slope, intercept = np.polyfit(x, smooth, 1)
trendline = slope * x + intercept

# Detrend the signal
detrended_prices = smooth - trendline

# Run FFT on the detrended result
# fft_result = np.fft.fft(detrended_prices)
window = np.hanning(len(velocity))
windowed_signal = velocity * window

# Run FFT
fft_result = np.fft.fft(windowed_signal)
# Perform FFT on the smoothed price data
#fft_result = np.fft.fft(velocity)
#fft_result = np.fft.fft(smooth)
#frequencies = np.fft.fftfreq(len(smooth))
frequencies = np.fft.fftfreq(len(smooth), d=1.0)  # cycles per candle

# Get the magnitude of the FFT result
fft_magnitude = np.abs(fft_result)

# Only look at the positive frequencies (first half of the result)
half_len = len(smooth) // 2
pos_frequencies = frequencies[1:half_len]
pos_magnitude = fft_magnitude[1:half_len]

# Convert positive frequencies (cycles per candle) to periods (candles per cycle)
periods = np.zeros_like(pos_frequencies)
positive_mask = pos_frequencies > 0
periods[positive_mask] = 1.0 / pos_frequencies[positive_mask]


min_cycle = 10
max_cycle = 80

valid = (
    (1 / pos_frequencies >= min_cycle) &
    (1 / pos_frequencies <= max_cycle)
)

filtered_freqs = pos_frequencies[valid]
filtered_mag = pos_magnitude[valid]
filtered_periods = periods[valid]

if len(filtered_mag) == 0:
    dominant_frequency = 0.0
    dominant_cycle_length_fft = None
else:
    idx = np.argmax(filtered_mag)
    dominant_frequency = filtered_freqs[idx]
    dominant_cycle_length_fft = int(round(filtered_periods[idx]))

# Calculate the dominant cycle length in candles (explicit)
dominant_cycle_length = dominant_cycle_length_fft ##should be 1/2 to 1/4 of candles total


print("\n=== FFT CYCLE EXTRACTION ===")
print(f"Dominant Frequency: {dominant_frequency:.6f}")
print(f"Dominant Cycle Length: {dominant_cycle_length} candles")

# ======================================
# PREDICT NEXT TURNING POINT USING FFT
# ======================================

fft_next_turn_event = None
fft_next_turn_candles = None
fft_predicted_time = None

# === In the FFT Section ===
if dominant_cycle_length:
    fft_next_turn_candles = dominant_cycle_length // 2
    fft_next_turn_event = 'Peak' if current_slope > 0 else 'Valley'
    
    # Clean, linear time mapping:
    fft_predicted_time = get_future_trading_time(df['time'].iloc[-1], fft_next_turn_candles)

# ======================================
# WAVELET CYCLE EXTRACTION
# ======================================

# Define the wavelet and scales
wavelet = 'cmor1.5-1.0'  # Complex Morlet wavelet
scales = np.arange(1, 128)  # Range of scales to analyze

# Perform the Continuous Wavelet Transform (CWT)
coefficients, frequencies = pywt.cwt(velocity, scales, wavelet, sampling_period=1,precision=12)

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
    wavelet_next_turn_candles = int(dominant_scale // 2)
    wavelet_next_turn_event = 'Peak' if current_slope > 0 else 'Valley'
    
    # Clean, linear time mapping:
    wavelet_predicted_time = get_future_trading_time(df['time'].iloc[-1], wavelet_next_turn_candles)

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
# WAVELET AND FFT RESULTS AND PREDICTIONS
# ======================================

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
def compute_multitrend(hourly_df, daily_window=DAILY_SMA_WINDOW, weekly_window=WEEKLY_SMA_WINDOW):
    """
    Return two pd.Series aligned to hourly_df.index: (daily_trend_hourly, weekly_trend_hourly)
    """
    # hourly_df must have a DatetimeIndex named by time
    daily = hourly_df['close'].resample('D').last()
    daily_sma = daily.rolling(window=daily_window).mean()
    daily_trend = daily > daily_sma

    weekly = hourly_df['close'].resample('W').last()
    weekly_sma = weekly.rolling(window=weekly_window).mean()
    weekly_trend = weekly > weekly_sma

    # forward-fill the daily/weekly trend values to every hourly index
    daily_trend_hourly = daily_trend.reindex(hourly_df.index, method='ffill').fillna(False)
    weekly_trend_hourly = weekly_trend.reindex(hourly_df.index, method='ffill').fillna(False)

    return daily_trend_hourly.astype(bool), weekly_trend_hourly.astype(bool)

# Ensure hourly DataFrame (DatetimeIndex)
hourly_df = df.set_index('time').sort_index()

# Compute aligned multi-timeframe trend series
daily_trend_hourly, weekly_trend_hourly = compute_multitrend(hourly_df)

def _check_alignment(pred_time, event, hourly_idx, daily_series, weekly_series):
    """Return (aligned:bool, daily:bool, weekly:bool). pred_time is a Timestamp."""
    if pred_time is None:
        return None, None, None
    # find last known index <= pred_time
    pos = hourly_idx.get_indexer([pred_time], method='ffill')[0]
    if pos == -1:
        # if pred_time is earlier than first index, use first
        pos = 0
    daily_val = bool(daily_series.iloc[pos])
    weekly_val = bool(weekly_series.iloc[pos])
    aligned = (daily_val and weekly_val) if event == 'Peak' else (not daily_val and not weekly_val)
    return aligned, daily_val, weekly_val

# Annotate FFT prediction alignment
if fft_next_turn_event and fft_next_turn_candles and fft_predicted_time is not None:
    aligned, daily_ok, weekly_ok = _check_alignment(
        fft_predicted_time, fft_next_turn_event, hourly_df.index, daily_trend_hourly, weekly_trend_hourly
    )
    if aligned is True:
        fft_prediction_string = (fft_prediction_string or "") + f"  [Aligned with daily={daily_ok} weekly={weekly_ok}]"
    elif aligned is False:
        fft_prediction_string = (fft_prediction_string or "") + f"  [Not aligned: daily={daily_ok} weekly={weekly_ok}]"

# Annotate Wavelet prediction alignment
if wavelet_next_turn_event and wavelet_next_turn_candles and wavelet_predicted_time is not None:
    aligned, daily_ok, weekly_ok = _check_alignment(
        wavelet_predicted_time, wavelet_next_turn_event, hourly_df.index, daily_trend_hourly, weekly_trend_hourly
    )
    if aligned is True:
        wavelet_prediction_string = (wavelet_prediction_string or "") + f"  [Aligned with daily={daily_ok} weekly={weekly_ok}]"
    elif aligned is False:
        wavelet_prediction_string = (wavelet_prediction_string or "") + f"  [Not aligned: daily={daily_ok} weekly={weekly_ok}]"

# Write predictions atomically (overwrite every run/hour)
pred_file = "predictions.txt"
with open(pred_file + ".tmp", "w", encoding="utf-8") as f:
    if fft_prediction_string:
        f.write(fft_prediction_string + "\n")
    if wavelet_prediction_string:
        f.write(wavelet_prediction_string + "\n")
