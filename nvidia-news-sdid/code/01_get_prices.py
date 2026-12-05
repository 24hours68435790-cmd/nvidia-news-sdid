"""Download daily closing prices from the public Nasdaq.com historical-quote API.

Output: data/prices.csv  (columns: date, ticker, close)
Re-running this script re-downloads the data; the CSV in data/ is the snapshot
used in the paper (retrieved 4 December 2026).
"""
import json, subprocess, time
from pathlib import Path
import pandas as pd

START, END = "2026-05-01", "2026-12-03"
TREATED = ["NVDA"]
# Donor pool: large US-listed AI / semiconductor / hyperscaler stocks with a full price history.
DONORS = ["MSFT", "GOOGL", "AMZN", "META", "AAPL", "ORCL", "IBM", "CRM", "ADBE", "NOW", "PLTR",
          "CSCO", "DELL", "SMCI", "AVGO", "AMD", "INTC", "QCOM", "ARM", "MRVL", "MU", "TXN", "ADI",
          "TSM", "ASML", "AMAT", "LRCX", "KLAC"]
BENCHMARKS = {"QQQ": "etf", "SPY": "etf"}   # used only for the market-model check

def fetch(ticker, assetclass="stocks"):
    url = (f"https://api.nasdaq.com/api/quote/{ticker}/historical?assetclass={assetclass}"
           f"&fromdate={START}&todate={END}&limit=9999")
    # Nasdaq.com rejects Python's urllib (HTTP 403) but accepts curl, which ships with macOS/Linux.
    raw = subprocess.run(["curl", "-s", "-m", "30", "-A", "Mozilla/5.0", "-H", "Accept: application/json", url],
                         capture_output=True, text=True, check=True).stdout
    rows = json.loads(raw)["data"]["tradesTable"]["rows"]
    df = pd.DataFrame(rows)[["date", "close"]]
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df["close"] = df["close"].str.replace(r"[$,]", "", regex=True).astype(float)
    df["ticker"] = ticker
    return df

if __name__ == "__main__":
    out = []
    for t in TREATED + DONORS:
        out.append(fetch(t)); time.sleep(1)
    for t, ac in BENCHMARKS.items():
        out.append(fetch(t, ac)); time.sleep(1)
    df = pd.concat(out).sort_values(["ticker", "date"])
    path = Path(__file__).resolve().parents[1] / "data" / "prices.csv"
    df[["date", "ticker", "close"]].to_csv(path, index=False, date_format="%Y-%m-%d")
    print(df.groupby("ticker")["date"].agg(["min", "max", "count"]))
