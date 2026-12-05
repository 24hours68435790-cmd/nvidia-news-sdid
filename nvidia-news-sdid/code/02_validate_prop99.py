"""Check our sdid.py against the published numbers in Arkhangelsky et al. (2021), Table 1.

California's 1989 tobacco tax (Proposition 99), 38 control states, 1970-2000.
Published: DiD -27.3, SC -19.6, SDID -15.6 (packs per capita).
Data file: california_prop99.csv, shipped with the authors' R package `synthdid`.
"""
from pathlib import Path
import pandas as pd
import sdid

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "california_prop99.csv", sep=";")
wide = df.pivot(index="State", columns="Year", values="PacksPerCapita")
treated_states = df.loc[df.treated == 1, "State"].unique()
wide = pd.concat([wide.drop(treated_states), wide.loc[treated_states]])   # treated row last
T0 = int((df.loc[df.treated == 1].groupby("Year").size().index.min() - wide.columns.min()))
Y, N0 = wide.to_numpy(), len(wide) - len(treated_states)

published = {"did": -27.3, "sc": -19.6, "sdid": -15.6}
rows = []
for m in ["did", "sc", "sdid"]:
    est = sdid.estimate(Y, N0, T0, m)
    rows.append({"method": m, "ours": round(est, 2), "published": published[m]})
se, _ = sdid.placebo_se(Y, N0, T0, "sdid")
out = pd.DataFrame(rows)
print(out.to_string(index=False))
print(f"SDID placebo s.e. = {se:.2f} (exhaustive: each of the 38 control states used once as a placebo)")
(ROOT / "output").mkdir(exist_ok=True)
out.to_csv(ROOT / "output" / "validation_prop99.csv", index=False)
