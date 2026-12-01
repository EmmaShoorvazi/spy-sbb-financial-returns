"""Download SPY daily prices and save them to data/spy_daily.csv.

Run on your own machine:  python get_spy_data.py
Needs:  pip install yfinance pandas
"""
import os
import yfinance as yf

START, END = "2000-01-01", "2026-12-01"   # END is exclusive -> last day = 2026-11-30

os.makedirs("data", exist_ok=True)
df = yf.download("SPY", start=START, end=END, auto_adjust=True, progress=False)
if hasattr(df.columns, "levels"):          # newer yfinance returns a MultiIndex
    df.columns = df.columns.get_level_values(0)
df = df[["Close"]].rename(columns={"Close": "AdjClose"}).dropna()
df.index.name = "Date"
df.to_csv("data/spy_daily.csv")
print(f"Saved {len(df)} rows, {df.index[0].date()} -> {df.index[-1].date()} to data/spy_daily.csv")
