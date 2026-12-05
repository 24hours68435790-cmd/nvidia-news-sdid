"""Main analysis: synthetic difference-in-differences for NVIDIA's November 2026 leadership crisis.

Treated unit : NVDA.   Donor pool : 28 large US-listed AI / semiconductor / hyperscaler stocks.
Outcome      : 100 x log(closing price), so effects read as (log) percentage points.
Pre-period   : 1 May 2026 - 5 Nov 2026 (the spy story broke after the 5 Nov close).
Post-period  : 6 Nov 2026 - 3 Dec 2026 (18 trading days).

Writes every number used in Chapter 3 to ../output/*.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sdid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TREATED = "NVDA"
COMPETITORS = ["AMD", "INTC", "AVGO", "MRVL", "ARM", "QCOM"]          # sell rival AI / data-centre chips
SUPPLY_CHAIN = ["TSM", "ASML", "AMAT", "LRCX", "KLAC", "MU", "SMCI", "DELL"]  # make, equip or build NVIDIA systems
MAIN_START = "2026-11-06"

# First trading day on which each piece of news could move the price (sources in Table 1 of the paper).
EVENTS = [
    ("2026-11-06", "E1", "Spy report; Congress asks for briefing"),
    ("2026-11-09", "E2", "Huang admits affair; board opens probe"),
    ("2026-11-12", "E3", "Second-affair report; Huang resigns"),
    ("2026-11-18", "E4", "Q3 earnings beat (non-scandal news)"),
    ("2026-11-20", "E5", "Reported SEC probe; AI-wide sell-off"),
    ("2026-11-23", "E6", "Board reinstates Huang"),
    ("2026-12-01", "E7", "Closed-door House testimony"),
]
PLACEBO_DAY = ("2026-11-05", "P0", "AI-chip sell-off, no NVIDIA news")


def load_panel():
    px = pd.read_csv(ROOT / "data" / "prices.csv", parse_dates=["date"])
    px = px.pivot(index="date", columns="ticker", values="close")
    return 100 * np.log(px)


def matrix(panel, donors, start, pre_from=None):
    """Return Y (donors first, treated last), N0, T0 and the date index."""
    p = panel if pre_from is None else panel.loc[pre_from:]
    W = p[donors + [TREATED]].T
    T0 = int((W.columns < pd.Timestamp(start)).sum())
    return W.to_numpy(), len(donors), T0, W.columns


def fit(Y, N0, T0, method="sdid"):
    tau, omega, lam = sdid.estimate(Y, N0, T0, method, return_weights=True)
    se, placebos = sdid.placebo_se(Y, N0, T0, method)
    p = (1 + np.sum(np.abs(placebos) >= abs(tau))) / (1 + len(placebos))   # permutation p-value
    return dict(tau=tau, se=se, p=p, omega=omega, lam=lam)


def placebo_paths(Y, N0, T0):
    """Effect path for every donor pretending to be treated (others as its donors)."""
    paths = []
    controls = Y[:N0]
    for j in range(N0):
        Yp = np.vstack([np.delete(controls, j, axis=0), controls[j:j + 1]])
        _, om, lam = sdid.estimate(Yp, N0 - 1, T0, "sdid", return_weights=True)
        paths.append(sdid.effect_path(Yp, N0 - 1, T0, om, lam))
    return np.array(paths)


if __name__ == "__main__":
    panel = load_panel()
    all_donors = [c for c in panel.columns if c not in (TREATED, "QQQ", "SPY")]

    # ------------------------------------------------ 1. main estimate, three estimators
    Y, N0, T0, dates = matrix(panel, all_donors, MAIN_START)
    rows = []
    for m, label in [("did", "Difference-in-differences"), ("sc", "Synthetic control"), ("sdid", "Synthetic DiD")]:
        r = fit(Y, N0, T0, m)
        rows.append(dict(method=label, estimate=r["tau"], se=r["se"], ci_low=r["tau"] - 1.96 * r["se"],
                         ci_high=r["tau"] + 1.96 * r["se"], perm_p=r["p"]))
        if m == "sdid":
            main = r
    pd.DataFrame(rows).round(3).to_csv(OUT / "main_estimates.csv", index=False)

    pd.DataFrame({"ticker": all_donors, "omega": main["omega"]}).sort_values("omega", ascending=False) \
        .round(4).to_csv(OUT / "donor_weights.csv", index=False)
    pd.DataFrame({"date": dates[:T0].date, "lambda": main["lam"]}).query("`lambda` > 0") \
        .round(4).to_csv(OUT / "time_weights.csv", index=False)

    # ------------------------------------------------ 2. daily path, synthetic NVIDIA, placebo band
    path = sdid.effect_path(Y, N0, T0, main["omega"], main["lam"])
    synth = Y[N0] - path                                  # synthetic NVIDIA on NVIDIA's own level
    pl = placebo_paths(Y, N0, T0)
    pre_rmse = np.sqrt(np.mean(path[T0 - 60:T0] ** 2))   # fit over the last 60 pre-period days
    dfp = pd.DataFrame({"date": dates.date, "nvda": Y[N0], "synthetic": synth, "effect": path,
                        "placebo_lo": np.percentile(pl, 2.5, axis=0), "placebo_hi": np.percentile(pl, 97.5, axis=0)})
    dfp.round(3).to_csv(OUT / "effect_path.csv", index=False)

    # ------------------------------------------------ 3. event-day jumps with placebo inference
    idx = {d: i for i, d in enumerate(pd.DatetimeIndex(dates).strftime("%Y-%m-%d"))}
    pre_jumps = np.diff(path[:T0])
    ev_rows = []
    for d, code, label in [PLACEBO_DAY] + EVENTS:
        i = idx[d]
        jump = path[i] - path[i - 1]
        pj = pl[:, i] - pl[:, i - 1]
        ev_rows.append(dict(code=code, date=d, event=label, nvda_jump=jump,
                            nvda_return=Y[N0, i] - Y[N0, i - 1], synthetic_return=synth[i] - synth[i - 1],
                            z_vs_pre=jump / pre_jumps.std(ddof=1),
                            perm_p=(1 + np.sum(np.abs(pj) >= abs(jump))) / (1 + len(pj)),
                            cumulative_effect=path[i]))
    pd.DataFrame(ev_rows).round(3).to_csv(OUT / "event_jumps.csv", index=False)

    # ------------------------------------------------ 4. robustness
    rob = []
    def add(spec, donors, start, pre_from=None):
        Yr, n0, t0, _ = matrix(panel, donors, start, pre_from)
        r = fit(Yr, n0, t0, "sdid")
        rob.append(dict(spec=spec, donors=n0, pre_days=t0, post_days=Yr.shape[1] - t0,
                        estimate=r["tau"], se=r["se"], perm_p=r["p"]))
    add("Main: all 28 donors, start 6 Nov", all_donors, MAIN_START)
    add("Start 5 Nov (sell-off day counted as treated)", all_donors, "2026-11-05")
    add("Start 9 Nov (admission and board probe)", all_donors, "2026-11-09")
    add("Drop chip competitors (6)", [d for d in all_donors if d not in COMPETITORS], MAIN_START)
    add("Drop supply chain (8)", [d for d in all_donors if d not in SUPPLY_CHAIN], MAIN_START)
    add("Platforms and software only", [d for d in all_donors if d not in COMPETITORS + SUPPLY_CHAIN], MAIN_START)
    add("Shorter pre-period (from 1 Aug)", all_donors, MAIN_START, "2026-08-01")
    # Window ending before the reinstatement: effect of the resignation phase alone.
    Yw, n0, t0, dw = matrix(panel.loc[:"2026-11-20"], all_donors, MAIN_START)
    r = fit(Yw, n0, t0, "sdid")
    rob.append(dict(spec="Crisis phase only (6-20 Nov)", donors=n0, pre_days=t0, post_days=Yw.shape[1] - t0,
                    estimate=r["tau"], se=r["se"], perm_p=r["p"]))
    Yw, n0, t0, dw = matrix(panel, all_donors, "2026-11-23")
    Yw = np.hstack([Yw[:, :int((dw < pd.Timestamp(MAIN_START)).sum())], Yw[:, t0:]])  # drop 6-20 Nov
    t0 = int((dw < pd.Timestamp(MAIN_START)).sum())
    r = fit(Yw, n0, t0, "sdid")
    rob.append(dict(spec="After reinstatement only (23 Nov-3 Dec)", donors=n0, pre_days=t0,
                    post_days=Yw.shape[1] - t0, estimate=r["tau"], se=r["se"], perm_p=r["p"]))
    # In-time placebo: pretend the event happened on 1 Oct, using only data before 6 Nov.
    Yf, n0, t0, _ = matrix(panel.loc[:"2026-11-05"], all_donors, "2026-10-01")
    r = fit(Yf, n0, t0, "sdid")
    rob.append(dict(spec="In-time placebo: fake event 1 Oct", donors=n0, pre_days=t0, post_days=Yf.shape[1] - t0,
                    estimate=r["tau"], se=r["se"], perm_p=r["p"]))
    pd.DataFrame(rob).round(3).to_csv(OUT / "robustness.csv", index=False)

    # ------------------------------------------------ 5. classical market-model event study (comparison)
    ret = panel.diff()
    est = ret.loc[:"2026-11-05"].dropna()
    beta = np.polyfit(est["QQQ"], est[TREATED], 1)
    ar = ret[TREATED] - (beta[1] + beta[0] * ret["QQQ"])
    car = ar.loc[MAIN_START:].cumsum()
    mm = pd.DataFrame({"date": car.index.date, "abnormal_return": ar.loc[MAIN_START:].values, "car": car.values})
    mm.round(3).to_csv(OUT / "market_model_car.csv", index=False)

    # ------------------------------------------------ 6. dollar value of the effect
    shares_bn = 3.63e3 / 150.57          # market cap $3.63T at the 3 Dec close of $150.57 (Motley Fool quote page)
    last = dfp.iloc[-1]
    cf_price = np.exp(last["synthetic"] / 100)
    summary = dict(
        pre_rmse_last60=pre_rmse, att=main["tau"], att_se=main["se"], att_p=main["p"],
        effect_3dec=last["effect"], actual_price_3dec=np.exp(last["nvda"] / 100),
        counterfactual_price_3dec=cf_price, shares_bn=shares_bn,
        value_gap_bn=(cf_price - np.exp(last["nvda"] / 100)) * shares_bn,
        mm_beta=beta[0], mm_car_3dec=car.iloc[-1],
        min_effect=path[T0:].min(), min_effect_date=str(dates[T0 + int(np.argmin(path[T0:]))].date()),
        n_donors_positive_weight=int((main["omega"] > 1e-4).sum()),
    )
    pd.Series(summary).to_csv(OUT / "summary.csv", header=["value"])
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(pd.DataFrame(ev_rows).round(2).to_string(index=False))
    print(pd.DataFrame(rob).round(2).to_string(index=False))
    print(pd.Series(summary).to_string())
