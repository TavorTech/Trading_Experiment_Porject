import yfinance as yf
import pandas as pd
import numpy as np
import pywt
from filterpy.kalman import KalmanFilter
from datetime import datetime
import time
import tkinter as tk
from scipy.signal import find_peaks

# ======================================
# DATA FETCHING & ANALYSIS LOGIC
# ======================================

def kalman_smooth(data):
    """Apply Kalman filter to smooth the price data."""
    kf = KalmanFilter(dim_x=2, dim_z=1)  # 2 state variables, 1 measurement
    kf.x = np.array([data[0], 0])        # Initial state: [position, velocity]
    kf.F = np.array([[1, 1], [0, 1]])    # State transition matrix
    kf.H = np.array([[1, 0]])            # Measurement function
    kf.P *= 1000                         # Covariance matrix
    kf.R = 5                             # Measurement noise
    kf.Q = np.array([[1, 0], [0, 1]])    # Process noise

    smoothed_data = []
    for z in data:
        kf.predict()
        kf.update(z)
        smoothed_data.append(kf.x[0])    # Append the position (smoothed value)

    return np.array(smoothed_data)

def run_update_and_analysis():
    """Fetches new data, runs calculations, and overwrites predictions.txt"""
    try:
        # 1. FETCH DATA (Replacing old gold_data_updater.py)
        gold_ticker = yf.Ticker("GC=F")
        data = gold_ticker.history(period="5d", interval="1h")
        if data.empty:
            with open("predictions.txt", "w") as f:
                f.write("Warning: Market closed or empty data.")
            return
        
        # Format columns cleanly to match your expected logic
        df = data.reset_index()
        df.columns = [c.lower() for c in df.columns]
        df.to_csv("data.csv", index=False)

        # 2. WAVELET & KALMAN MATH (Replacing old gold_wavelets.py)
        prices = df['close'].values
        smooth = kalman_smooth(prices)
        
        velocity = np.gradient(smooth)
        current_slope = velocity[-1]
        
        # Wavelet Cycle Extraction
        wavelet = 'cmor1.5-1.0'  # Complex Morlet wavelet
        scales = np.arange(1, 128)
        coefficients, _ = pywt.cwt(smooth, scales, wavelet)
        power = np.abs(coefficients) ** 2
        
        dominant_scale = scales[np.argmax(power.mean(axis=1))]
        wavelet_candles = int(dominant_scale // 2)
        
        # Prediction target calculation
        event = 'Peak' if current_slope > 0 else 'Valley'
        pred_val = smooth[-1] + current_slope * wavelet_candles

        # 3. OVERWRITE THE TEXT FILE
        output = (
            f"GOLD PREDICTION ({datetime.now().strftime('%H:%M')})\n"
            f"Type: {event}\n"
            f"Target: ${pred_val:.2f}\n"
            f"In Approx: {wavelet_candles} hours"
        )
        with open("predictions.txt", "w") as f:
            f.write(output)
            
    except Exception as e:
        with open("predictions.txt", "w") as f:
            f.write(f"Error updating data: {str(e)[:60]}")

# ======================================
# WINDOWS WIDGET UI (TKINTER)
# ======================================

class GoldWidget:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Gold Tracker")
        
        # Window attributes for a minimalist widget feel
        self.root.overrideredirect(True)       # Frameless window (removes standard top bar)
        self.root.attributes("-topmost", True)  # Forces window to stay on top of other apps
        self.root.geometry("250x100+10+10")     # Set width x height + X position + Y position
        self.root.configure(bg="#1e1e1e")       # Deep dark background style

        # Single label to display text output from predictions.txt
        self.label = tk.Label(
            self.root, 
            text="Initializing...", 
            fg="gold", 
            bg="#1e1e1e", 
            font=("Segoe UI", 10, "bold"), 
            justify="left"
        )
        self.label.pack(expand=True, fill="both", padx=10, pady=5)

        # Mouse Dragging Events (Enables moving the frameless window around)
        self.root.bind("<Button-1>", self.start_move)
        self.root.bind("<B1-Motion>", self.do_move)
        
        # Right-click anywhere on the window to exit the application completely
        self.root.bind("<Button-3>", lambda e: self.root.destroy())

        # Start the non-blocking loop engine
        self.update_loop()
        self.root.mainloop()

    def start_move(self, event):
        self.x = event.x
        self.y = event.y

    def do_move(self, event):
        deltax = event.x - self.x
        deltay = event.y - self.y
        x = self.root.winfo_x() + deltax
        y = self.root.winfo_y() + deltay
        self.root.geometry(f"+{x}+{y}")

    def update_loop(self):
        # Visually notify user we are fetching updates
        self.label.config(text="Updating metrics...")
        self.root.update()

        # Run mathematical analysis block
        run_update_and_analysis()
        
        # Update the layout label with the fresh txt content
        try:
            with open("predictions.txt", "r") as f:
                content = f.read()
                self.label.config(text=content)
        except Exception:
            self.label.config(text="Error reading\npredictions.txt")

        # Non-blocking pause: schedules update_loop to run again in 1 hour (3,600,000 ms)
        self.root.after(3600000, self.update_loop)

if __name__ == "__main__":
    GoldWidget()