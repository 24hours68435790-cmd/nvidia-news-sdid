# When News Moves Value — replication package

Synthetic difference-in-differences (SDID) estimate of how NVIDIA's November 2026 leadership crisis
(spy-affair reports, the CEO's resignation on 12 Nov and reinstatement on 22–23 Nov) changed its stock
value, against a synthetic NVIDIA built from 28 other AI, semiconductor and hyperscaler stocks.

Signature Work, Duke Kunshan University. Author: Feiyu Li. Mentor: Luyao Zhang.

## Run it

```bash
pip install -r requirements.txt
./run_all.sh            # uses the data snapshot in data/ (about 4 minutes on a laptop)
./run_all.sh --refresh  # re-downloads prices and news first
```

No API keys, no paid services and no AI tools are needed. Every table and figure in the paper is
written by the scripts into `output/`.

## Files

| Path | What it is |
|---|---|
| `code/sdid.py` | The SDID estimator: a line-by-line numpy port of the authors' R package `synthdid` |
| `code/01_get_prices.py` | Daily closes, 1 May – 3 Dec 2026, from the public Nasdaq.com historical-quote API |
| `code/02_validate_prop99.py` | Re-runs the paper's California Proposition 99 example; must print −27.3 / −19.6 / −15.6 |
| `code/03_get_gdelt.py` | Daily NVIDIA news volume and tone from the GDELT 2.0 DOC API |
| `code/04_sdid_nvidia.py` | Main estimate, daily effect path, event-day tests, robustness, market-model check |
| `code/05_news_tone.py` | News coverage and tone against daily abnormal returns |
| `code/06_figures.py` | Figures 2–7 |
| `data/prices.csv` | Price snapshot used in the paper (retrieved 4 Dec 2026) |
| `data/gdelt_nvidia.csv` | GDELT snapshot (retrieved 4 Dec 2026) |
| `data/california_prop99.csv` | Validation data shipped with `synthdid` |
| `output/` | Every number reported in the paper |

## Notes

* Outcome is 100 × log(closing price), so effects are in log points (≈ percent for small values).
* Closing prices are not adjusted for dividends; NVIDIA's $0.25 dividend (ex-date 2 Dec) is 0.17% of price.
* Standard errors use the placebo method (Algorithm 4 in Arkhangelsky et al., 2021), cycling once
  through every donor stock; with 28 donors the smallest possible permutation p-value is 1/29 = 0.034.

## Reference

Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W., & Wager, S. (2021). Synthetic
difference-in-differences. *American Economic Review, 111*(12), 4088–4118. https://doi.org/10.1257/aer.20190159
