"""Daily news coverage and tone for NVIDIA from the GDELT 2.0 DOC API (free, no key).

timelinevolraw : number of matching online news articles per day (worldwide, all languages)
timelinetone   : average tone of those articles (GDELT's dictionary-based score; <0 = negative)
GDELT only serves the most recent ~3 months, so this snapshot (retrieved 4 Dec 2026) is kept in data/.
Output: data/gdelt_nvidia.csv
"""
import csv, io, subprocess, time
from pathlib import Path
import pandas as pd

QUERY = '(nvidia OR "jensen huang")'
START, END = "20260907000000", "20261203235959"

def fetch(mode):
    url = ("https://api.gdeltproject.org/api/v2/doc/doc?query=" + QUERY.replace(" ", "%20").replace('"', "%22")
           + f"&mode={mode}&startdatetime={START}&enddatetime={END}&timelinesmooth=0&format=csv")
    for attempt in range(8):
        raw = subprocess.run(["curl", "-s", "-m", "60", url], capture_output=True, text=True).stdout
        if raw.lstrip("﻿").startswith("Date"):
            break
        time.sleep(20)                       # GDELT asks for at most one request every 5 seconds
    else:
        raise RuntimeError("GDELT kept refusing the request: " + raw[:200])
    df = pd.read_csv(io.StringIO(raw.lstrip("﻿")))
    df.columns = [c.strip() for c in df.columns]
    return df

if __name__ == "__main__":
    vol = fetch("timelinevolraw"); time.sleep(8)
    tone = fetch("timelinetone")
    print(vol.head(), tone.head(), sep="\n")
    vol = vol.pivot_table(index="Date", columns="Series", values="Value", aggfunc="sum")
    tone = tone.pivot_table(index="Date", columns="Series", values="Value", aggfunc="mean")
    out = pd.DataFrame({"articles": vol.iloc[:, 0], "tone": tone.iloc[:, 0]})
    if vol.shape[1] > 1:                      # volraw also returns total monitored articles per day
        out["all_articles"] = vol.iloc[:, 1]
    out.index = pd.to_datetime(out.index).date
    out.index.name = "date"
    out.to_csv(Path(__file__).resolve().parents[1] / "data" / "gdelt_nvidia.csv")
    print(out.tail(30))
