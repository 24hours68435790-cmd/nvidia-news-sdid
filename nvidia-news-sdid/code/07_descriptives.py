"""Descriptive statistics for the donor pool (Appendix Table A1 and Section 3.2 of the paper).

For NVIDIA and each of the 28 donor stocks, over the pre-period (1 May - 5 Nov 2026):
  sd_pre    standard deviation of daily log returns, in log points
  corr_pre  correlation of daily log returns with NVIDIA's
and over the post-period (5 Nov close -> 3 Dec close):
  chg_post  change in 100 x log(price), i.e. the raw post-period move
plus the SDID donor weight omega from the main specification (output/donor_weights.csv).
Writes ../output/descriptives.csv. Reads only data/prices.csv and output/donor_weights.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"

GROUPS = {
    "Platforms": ["MSFT", "GOOGL", "AMZN", "META", "AAPL", "ORCL", "IBM", "CSCO"],
    "AI software": ["CRM", "ADBE", "NOW", "PLTR"],
    "Servers": ["DELL", "SMCI"],
    "Chip design": ["AMD", "INTC", "AVGO", "QCOM", "ARM", "MRVL", "MU", "TXN", "ADI"],
    "Chip manufacturing": ["TSM", "ASML", "AMAT", "LRCX", "KLAC"],
}
LAST_PRE, LAST_POST = "2026-11-05", "2026-12-03"

px = pd.read_csv(ROOT / "data" / "prices.csv", parse_dates=["date"]).pivot(index="date", columns="ticker", values="close")
y = 100 * np.log(px)
ret = y.diff()
pre = ret.loc[:LAST_PRE].iloc[1:]
w = pd.read_csv(OUT / "donor_weights.csv").set_index("ticker")["omega"]

rows = [("NVDA", "Treated")] + [(t, g) for g, ts in GROUPS.items() for t in ts]
missing = set(y.columns) - {t for t, _ in rows} - {"SPY", "QQQ"}  # index ETFs, used only by the market-model check
assert not missing, f"tickers without a group: {missing}"
out = pd.DataFrame([{
    "ticker": t, "group": g,
    "sd_pre": pre[t].std(),
    "corr_pre": pre[t].corr(pre["NVDA"]) if t != "NVDA" else 1.0,
    "chg_post": y.loc[LAST_POST, t] - y.loc[LAST_PRE, t],
    "omega": 0.0 if t == "NVDA" else float(w.get(t, 0.0)),
} for t, g in rows])
out.round(4).to_csv(OUT / "descriptives.csv", index=False)

donors = out[out.ticker != "NVDA"]
print(f"pre-period trading days: {len(pre) + 1}; donors: {len(donors)}")
print(f"donor mean corr with NVDA: {donors.corr_pre.mean():.3f}; median sd: {donors.sd_pre.median():.2f}; NVDA sd: {out.sd_pre[0]:.2f}")
print(f"post move: NVDA {out.chg_post[0]:.1f}; donor median {donors.chg_post.median():.1f}; weighted {np.dot(donors.omega, donors.chg_post):.1f}")
