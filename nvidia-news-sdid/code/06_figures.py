"""All figures in the paper, drawn from the CSV files in ../output (run 04 and 05 first)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#b9b8b2", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220,
    "savefig.bbox": "tight", "lines.linewidth": 1.6,
})

ev = pd.read_csv(OUT / "event_jumps.csv", parse_dates=["date"])
events = ev[ev.code.str.startswith("E")]


def mark_events(ax, label_y=None):
    for _, e in events.iterrows():
        ax.axvline(e.date, color=INK2, lw=0.6, ls=":", zorder=0)
        if label_y is not None:
            # E4, E5 and E6 fall within one week; push the outer labels apart so they do not touch
            ha = {"E4": "right", "E6": "left"}.get(e.code, "center")
            ax.text(e.date, label_y, e.code, ha=ha, va="bottom", fontsize=7, color=INK2,
                    transform=ax.get_xaxis_transform())


def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))


path = pd.read_csv(OUT / "effect_path.csv", parse_dates=["date"]).set_index("date")

# ---------------------------------------------------------------- Figure 2: NVIDIA vs synthetic NVIDIA
p = path.loc["2026-08-01":]
base = p.loc[:"2026-11-05"].iloc[-1]
fig, ax = plt.subplots(figsize=(6.5, 2.9))
ax.plot(p.index, 100 * np.exp((p.nvda - base.nvda) / 100), color=BLUE, label="NVIDIA (actual)")
ax.plot(p.index, 100 * np.exp((p.synthetic - base.nvda) / 100), color=ORANGE, ls="--", label="Synthetic NVIDIA")
ax.axvspan(pd.Timestamp("2026-11-05 12:00"), p.index[-1], color="#f2f1ec", zorder=-1)
mark_events(ax, label_y=1.0)
ax.set_ylabel("Price index (5 Nov close = 100)")
date_axis(ax)
ax.legend(loc="lower left")
fig.savefig(FIG / "fig2_actual_vs_synthetic.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4: effect path + placebo band
p = path.loc["2026-09-01":]
fig, ax = plt.subplots(figsize=(6.5, 2.9))
ax.fill_between(p.index, p.placebo_lo, p.placebo_hi, color=GREY, alpha=0.45, lw=0,
                label="Middle 95% of 28 placebo firms")
ax.axhline(0, color=INK2, lw=0.8)
ax.plot(p.index, p.effect, color=BLUE, label="NVIDIA minus synthetic NVIDIA")
ax.axvspan(pd.Timestamp("2026-11-05 12:00"), p.index[-1], color="#f2f1ec", zorder=-1)
mark_events(ax, label_y=1.0)
lo = p.loc["2026-11-20", "effect"]
ax.annotate(f"{lo:.1f}", (pd.Timestamp("2026-11-20"), lo), xytext=(-24, -2), textcoords="offset points",
            fontsize=8, color=INK)
ax.annotate(f"{p.effect.iloc[-1]:.1f}", (p.index[-1], p.effect.iloc[-1]), xytext=(3, -3),
            textcoords="offset points", fontsize=8, color=INK)
ax.set_ylabel("Effect (log points ≈ %)")
date_axis(ax)
ax.legend(loc="lower left")
fig.savefig(FIG / "fig4_effect_path.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 5: event-day abnormal returns
fig, ax = plt.subplots(figsize=(6.5, 2.7))
rows = ev.reset_index(drop=True)
y = np.arange(len(rows))[::-1]
ax.barh(y, rows.nvda_jump, color=[BLUE if c.startswith("E") else GREY for c in rows.code], height=0.55)
ax.axvline(0, color=INK2, lw=0.8)
for yi, (_, r) in zip(y, rows.iterrows()):
    star = "*" if r.perm_p <= 0.05 else ""
    x = r.nvda_jump
    ax.text(x + (0.5 if x >= 0 else -0.5), yi, f"{x:+.1f}{star}", va="center",
            ha="left" if x >= 0 else "right", fontsize=8, color=INK)
ax.set_yticks(y)
ax.set_yticklabels([f"{r.code}  {r.date:%-d %b}  {r.event}" for _, r in rows.iterrows()], fontsize=8)
ax.set_xlabel("One-day abnormal return vs synthetic NVIDIA (log points)")
ax.set_xlim(-14, 26)
ax.grid(axis="y", visible=False)
fig.savefig(FIG / "fig5_event_jumps.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3: donor weights
w = pd.read_csv(OUT / "donor_weights.csv")
w = w[w.omega > 1e-4].sort_values("omega")
fig, ax = plt.subplots(figsize=(6.5, 3.0))
ax.barh(w.ticker, w.omega, color=ORANGE, height=0.6)
ax.set_xlabel("Weight in synthetic NVIDIA (ω)")
ax.tick_params(axis="y", labelsize=7.5)
ax.grid(axis="y", visible=False)
fig.savefig(FIG / "fig3_donor_weights.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 7: news coverage and tone (two panels, one axis each)
g = pd.read_csv(ROOT / "data" / "gdelt_nvidia.csv", parse_dates=["date"]).set_index("date")
# Days GDELT returned no matching articles are left blank, so the tone line breaks instead of bridging gaps.
g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
g.loc[~(g.articles > 0), "tone"] = np.nan
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 3.6), sharex=True, gridspec_kw={"hspace": 0.12})
a1.bar(g.index, g.articles, color=BLUE, width=0.8)
a1.set_ylabel("Articles per day")
mark_events(a1, label_y=1.0)
a2.axhline(0, color=INK2, lw=0.8)
a2.plot(g.index, g.tone, color=BLUE, marker="o", ms=2.5)
a2.set_ylabel("Average tone")
mark_events(a2)
date_axis(a2)
fig.savefig(FIG / "fig7_news.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 6: robustness forest plot
r = pd.read_csv(OUT / "robustness.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.1))
y = np.arange(len(r))[::-1]
cols = [BLUE if not s.startswith("In-time") else GREY for s in r.spec]
ax.errorbar(r.estimate, y, xerr=1.96 * r.se, fmt="none", ecolor=cols, elinewidth=1.4, capsize=0)
ax.scatter(r.estimate, y, color=cols, s=28, zorder=3)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(y)
ax.set_yticklabels(r.spec, fontsize=8)
ax.set_xlabel("Average effect over the window (log points), with ±1.96 placebo s.e.")
ax.grid(axis="y", visible=False)
fig.savefig(FIG / "fig6_robustness.png")
plt.close(fig)
print("figures written to", FIG)
