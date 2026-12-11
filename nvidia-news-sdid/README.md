# When News Moves Value — replication package

Synthetic difference-in-differences (SDID) estimate of how NVIDIA's November 2026 leadership crisis
(spy-affair reports, the CEO's resignation on 12 Nov and reinstatement on 22–23 Nov) changed its stock
value, against a synthetic NVIDIA built from 28 other AI, semiconductor and hyperscaler stocks.

Signature Work, Duke Kunshan University. Author: Feiyu Li. Mentor: Luyao Zhang.

## Run it

```bash
pip install -r requirements.txt
bash run_all.sh          # uses the data snapshot in data/ (about 4 minutes on a laptop)
bash run_all.sh --refresh  # re-downloads prices and news first
```

Or open it in Google Colab and choose Runtime → Run all: https://colab.research.google.com/github/24hours68435790-cmd/nvidia-news-sdid/blob/main/nvidia-news-sdid/notebooks/reproduce_in_colab.ipynb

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
| `code/07_descriptives.py` | Donor-pool descriptives: Appendix Table A1 and Section 3.2 |
| `notebooks/reproduce_in_colab.ipynb` | Reruns `run_all.sh` in Colab and shows every table and figure beside its CSV |
| `data/prices.csv` | Price snapshot used in the paper (retrieved 4 Dec 2026) |
| `data/gdelt_nvidia.csv` | GDELT snapshot (retrieved 4 Dec 2026) |
| `data/california_prop99.csv` | Validation data shipped with `synthdid` |
| `output/` | Every number reported in the paper |

## Map from each table and figure to its inputs

Run `bash run_all.sh` from the repository root; each row is written by the script named.
Chapter and section numbers refer to the Signature Work manuscript (version of 18 Dec 2026).

| Paper item | Script | Reads | Writes |
|---|---|---|---|
| Table 3 (estimator check, Prop 99) | `code/02_validate_prop99.py` | `data/california_prop99.csv` | `output/validation_prop99.csv` |
| Table 4 (main estimates) | `code/04_sdid_nvidia.py` | `data/prices.csv` | `output/main_estimates.csv` |
| Table 5 (event-day abnormal returns) | `code/04_sdid_nvidia.py` | `data/prices.csv` | `output/event_jumps.csv` |
| Table 6 (robustness) | `code/04_sdid_nvidia.py` | `data/prices.csv` | `output/robustness.csv` |
| Section 4.1 dollar figures, pre-period fit | `code/04_sdid_nvidia.py` | `data/prices.csv` | `output/summary.csv` |
| Section 4.4 (market-model check) | `code/04_sdid_nvidia.py` | `data/prices.csv` (incl. QQQ) | `output/market_model_car.csv`, `output/summary.csv` |
| Table 7 (news coverage and tone) | `code/05_news_tone.py` | `data/gdelt_nvidia.csv`, `output/effect_path.csv` | `output/news_periods.csv`, `output/news_regression.csv`, `output/news_daily.csv` |
| Table A1, Section 3.2 (donor pool) | `code/07_descriptives.py` | `data/prices.csv`, `output/donor_weights.csv` | `output/descriptives.csv` |
| Figure 2 (NVIDIA vs synthetic) | `code/06_figures.py` | `output/effect_path.csv` | `output/figures/fig2_actual_vs_synthetic.png` |
| Figure 3 (donor weights) | `code/06_figures.py` | `output/donor_weights.csv` | `output/figures/fig3_donor_weights.png` |
| Figure 4 (daily effect path) | `code/06_figures.py` | `output/effect_path.csv` | `output/figures/fig4_effect_path.png` |
| Figure 5 (event days) | `code/06_figures.py` | `output/event_jumps.csv` | `output/figures/fig5_event_jumps.png` |
| Figure 6 (robustness) | `code/06_figures.py` | `output/robustness.csv` | `output/figures/fig6_robustness.png` |
| Figure 7 (news) | `code/06_figures.py` | `data/gdelt_nvidia.csv` | `output/figures/fig7_news.png` |

Tables 1, 2 and 8 and Figure 1 contain no computed numbers.

## Notes

* Reference environment: macOS, Python 3.11.5, numpy 1.24.3, pandas 2.0.3, matplotlib 3.7.2, statsmodels 0.14.0. On this setup a rerun reproduces every CSV in `output/` bit for bit. On other platforms (e.g. Colab) the last floating-point digits of a few unrounded values can differ; the Colab notebook checks every CSV with a tolerance of 0.001 and reports the largest difference.
* Outcome is 100 × log(closing price), so effects are in log points (≈ percent for small values).
* Closing prices are not adjusted for dividends; NVIDIA's $0.25 dividend (ex-date 2 Dec) is 0.17% of price.
* Standard errors use the placebo method (Algorithm 4 in Arkhangelsky et al., 2021), cycling once
  through every donor stock; with 28 donors the smallest possible permutation p-value is 1/29 = 0.034.

## Reference

Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W., & Wager, S. (2021). Synthetic
difference-in-differences. *American Economic Review, 111*(12), 4088–4118. https://doi.org/10.1257/aer.20190159
