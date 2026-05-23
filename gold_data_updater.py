import yfinance as yf
import pandas as pd
from datetime import datetime
import time
import os

def fetch_gold_data():
    try:
        # 'GC=F' is the ticker for Gold Futures on Yahoo Finance
        gold_ticker = yf.Ticker("GC=F")
        
        # Fetch the most recent 1 hour of data
        data = gold_ticker.history(period="7d", interval="1h")
        
        if not data.empty:
            # Grab the absolute last row of data (the most recent hour)
            latest_row = data.iloc[-1]
            return latest_row
        else:
            print("Warning: Received empty data from Yahoo Finance. (Market might be closed)")
            return None
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

def parse_gold_data(latest_row):
    # Use the index of the latest_row as the timestamp
    timestamp = latest_row.name.isoformat()    
    # yfinance returns data as a Pandas Series, mapping directly to your OHLC structure
    return {
        "datetime": timestamp,
        "open": round(float(latest_row["Open"]), 2),
        "high": round(float(latest_row["High"]), 2),
        "low": round(float(latest_row["Low"]), 2),
        "close": round(float(latest_row["Close"]), 2)
    }

def update_gold_csv(file_name="data.csv"):

    # Download recent data
    gold = yf.Ticker("GC=F")

    df_new = gold.history(period="7d", interval="1h")

    if df_new.empty:
        print("No data received.")
        return

    # Reset index so Datetime becomes a column
    df_new = df_new.reset_index()

    # Keep only needed columns
    df_new = df_new[["Datetime", "Open", "High", "Low", "Close"]]

    # Rename columns
    df_new.columns = ["time", "open", "high", "low", "close"]

    # Preserve timezone
    df_new["time"] = df_new["time"].apply(lambda x: x.isoformat())

    # Round prices
    for col in ["open", "high", "low", "close"]:
        df_new[col] = df_new[col].round(2)

    # If CSV doesn't exist -> create it
    if not os.path.exists(file_name):
        df_new.to_csv(file_name, index=False)
        print(f"Created {file_name} with {len(df_new)} rows.")
        return

    # Load existing timestamps only
    existing_df = pd.read_csv(file_name, usecols=["datetime"])

    existing_times = set(existing_df["datetime"])

    # Keep only rows not already saved
    missing_rows = df_new[~df_new["time"].isin(existing_times)]

    if missing_rows.empty:
        print("No new rows to append.")
        return

    # Append missing rows only
    missing_rows.to_csv(
        file_name,
        mode="a",
        header=False,
        index=False
    )

    print(f"Appended {len(missing_rows)} new rows.")

def job():
    update_gold_csv()

# Schedule to run every hour at the top of the hour
# schedule.every().hour.at(":00").do(job)

print("Scheduler started. Press Ctrl+C to exit.")
# Run once immediately on startup to test it works
job()

# while True:
#     # schedule.run_pending()
#     # Calculate time until the next hour
#     now = datetime.now()
#     seconds_until_next_hour = 3600 - (now.minute * 60 + now.second)
    
#     # Sleep until the next hour
#     time.sleep(seconds_until_next_hour)