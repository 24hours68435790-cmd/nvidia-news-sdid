"""Supporting evidence: does daily news coverage/tone line up with NVIDIA's abnormal returns?

Abnormal return on trading day t = change in the SDID effect path (NVIDIA minus synthetic NVIDIA).
GDELT counts articles by UTC calendar day. News dated calendar day c is assigned to the first trading
day strictly after c, so that after-close and weekend stories land on the day the market could react.
This is descriptive: tone is not randomly assigned, and the regression is not a causal estimate.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"

path = pd.read_csv(OUT / "effect_path.csv", parse_dates=["date"]).set_index("date")
ar = path["effect"].diff().rename("abnormal_return")
g = pd.read_csv(ROOT / "data" / "gdelt_nvidia.csv", parse_dates=["date"]).set_index("date")

trading = ar.index
g["trading_day"] = [trading[trading > c].min() if (trading > c).any() else pd.NaT for c in g.index]
g = g.dropna(subset=["trading_day"])
g["tone_x_articles"] = g["tone"] * g["articles"]
daily = g.groupby("trading_day").agg(articles=("articles", "sum"), tone_x=("tone_x_articles", "sum"))
daily["tone"] = daily["tone_x"] / daily["articles"]
daily["log_articles"] = np.log1p(daily["articles"])
df = daily.join(ar, how="inner").dropna()
df.index.name = "date"
df[["articles", "tone", "abnormal_return"]].round(3).to_csv(OUT / "news_daily.csv")

X = sm.add_constant(df[["tone", "log_articles"]])
res = sm.OLS(df["abnormal_return"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
tab = pd.DataFrame({"coef": res.params, "se": res.bse, "p": res.pvalues})
tab.loc["n_days", "coef"] = res.nobs
tab.loc["r2", "coef"] = res.rsquared
tab.round(3).to_csv(OUT / "news_regression.csv")

pre = df.loc[: "2026-11-05"]
post = df.loc["2026-11-06":]
comp = pd.DataFrame({
    "period": ["8 Sep - 5 Nov", "6 Nov - 3 Dec"],
    "days": [len(pre), len(post)],
    "mean_articles_per_day": [pre["articles"].mean(), post["articles"].mean()],
    "mean_tone": [pre["tone"].mean(), post["tone"].mean()],
    "sd_abnormal_return": [pre["abnormal_return"].std(), post["abnormal_return"].std()],
})
comp.round(3).to_csv(OUT / "news_periods.csv", index=False)
print(res.summary().tables[1])
print(comp.round(2).to_string(index=False))
print("corr(tone, AR) =", round(df["tone"].corr(df["abnormal_return"]), 3))
