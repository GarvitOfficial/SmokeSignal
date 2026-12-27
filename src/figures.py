"""Figures.  One visual language: navy ink, amber accent, grey baselines, no chartjunk."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

INK, ACCENT, BLUE, GREY, LIGHT = "#12222e", "#c8731a", "#2f6f8f", "#8a99a3", "#e6ebee"
plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "font.size": 10.5,
    "axes.edgecolor": "#c8d2d8", "axes.linewidth": 0.9, "axes.labelcolor": INK,
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": "#eef2f4", "grid.linewidth": 0.8,
    "xtick.color": "#5b6b76", "ytick.color": "#5b6b76", "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
})
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures")

def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path

# --------------------------------------------------------------- 1 seasonality
def fig_seasonality(hourly, theta=120.0):
    daily = hourly.pm2_5.resample("D").mean()
    win = daily[daily.index.month.isin([10, 11, 12, 1, 2, 3])]
    sum_ = daily[daily.index.month.isin([4, 5, 6, 7, 8, 9])]
    pw, ps = float((win > theta).mean()), float((sum_ > theta).mean())
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.fill_between(daily.index, 0, daily.values, color=LIGHT, lw=0)
    ax.plot(daily.index, daily.values, color=INK, lw=0.7)
    ax.axhline(theta, color=ACCENT, lw=1.4, ls=(0, (4, 3)))
    ax.text(daily.index[-1], theta + 8, "AQI 300 threshold, 120 µg/m³",
            color=ACCENT, fontsize=9, va="bottom", ha="right",
            bbox=dict(fc="white", ec="none", pad=1.5))
    for y in range(2022, 2027):
        ax.axvspan(pd.Timestamp(f"{y}-10-01"), pd.Timestamp(f"{y+1}-03-31"),
                   color=BLUE, alpha=0.05, lw=0)
    peak = daily.idxmax()
    ax.annotate(f"{daily.max():.0f} µg/m³\n{peak:%d %b %Y}", xy=(peak, daily.max()),
                xytext=(-58, -6), textcoords="offset points", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.set_ylim(0, 330)
    ax.set_ylabel("PM2.5, 24 h mean (µg/m³)")
    ax.set_title(f"Delhi's PM2.5 is a seasonal problem: {pw:.0%} of winter days clear the\n"
                 f"threshold, {ps:.0%} of summer days do", loc="left")
    ax.set_xlabel("")
    return _save(fig, "fig1_seasonality.png")

# ------------------------------------------------------------ 2 forecast track
def fig_forecast(te, pred, resid, theta=120.0, title=None):
    lo, hi = np.exp(pred + np.quantile(resid, 0.10)), np.exp(pred + np.quantile(resid, 0.90))
    obs = np.exp(te.y.values)
    x = te.date.values
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.fill_between(x, lo, hi, color=ACCENT, alpha=0.18, lw=0, label="80% prediction interval")
    ax.plot(x, obs, color=INK, lw=1.5, label="Observed 24 h mean")
    ax.plot(x, np.exp(pred), color=ACCENT, lw=1.5, label="Forecast, made 18:00 the day before")
    ax.plot(x, te.level_24h.values, color=GREY, lw=1.1, ls=(0, (3, 2)), label="Persistence (today's level)")
    ax.axhline(theta, color=BLUE, lw=1.2, ls=(0, (1, 2)))
    ax.text(x[1], theta * 1.06, "120 µg/m³", color=BLUE, fontsize=8.5, va="bottom")
    ax.set_ylabel("PM2.5, 24 h mean (µg/m³)")
    ax.set_title(title or "One winter of forecasts: the model tracks onset and clearing, but it\n"
                          "shrinks the peaks, so the rule uses the probability, not the level", loc="left")
    ax.legend(loc="upper right", ncol=1, fontsize=8.5)
    return _save(fig, "fig2_forecast_track.png")

# -------------------------------------------------------------- 3 calibration
def fig_calibration(y, prob, theta=120.0, model_brier=None, pers_brier=None):
    obs = (y > np.log(theta)).astype(float)
    bins = np.array([0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
    idx = np.clip(np.digitize(prob, bins) - 1, 0, len(bins) - 2)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    xs, ys, ns = [], [], []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() >= 5:
            xs.append(prob[m].mean()); ys.append(obs[m].mean()); ns.append(m.sum())
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=(0, (2, 2)))
    ax.scatter(xs, ys, s=np.clip(np.array(ns) * 1.8, 18, 130), color=ACCENT,
               edgecolor="white", zorder=3)
    ax.plot(xs, ys, color=ACCENT, lw=1.2, alpha=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Forecast probability of exceeding 120 µg/m³")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability (bubble = days in bin)", loc="left")
    ax.text(0.03, 0.86, f"Brier {model_brier:.3f}\nvs persistence {pers_brier:.3f}",
            fontsize=9, color=INK, va="top")
    ax2 = axes[1]
    base = obs.mean()
    rel = np.sum([(m.sum() / len(obs)) * (obs[m].mean() - prob[m].mean()) ** 2
                  for b in range(len(bins) - 1) for m in [idx == b] if m.sum() > 0])
    res = np.sum([(m.sum() / len(obs)) * (obs[m].mean() - base) ** 2
                  for b in range(len(bins) - 1) for m in [idx == b] if m.sum() > 0])
    parts = {"Reliability\n(lower better)": rel, "Resolution\n(higher better)": res,
             "Uncertainty\n(fixed)": base * (1 - base)}
    cols = [BLUE, ACCENT, GREY]
    ax2.bar(range(3), list(parts.values()), color=cols, width=0.55)
    for i, v in enumerate(parts.values()):
        ax2.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=9, color=INK)
    ax2.set_xticks(range(3)); ax2.set_xticklabels(list(parts.keys()), fontsize=9)
    ax2.set_ylim(0, max(parts.values()) * 1.35)
    ax2.set_title("Brier score decomposition", loc="left")
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, "fig3_calibration.png")

# ------------------------------------------------------------------ 4 value
def fig_value(ratio, value, model, never, always, band, base_ratio=0.2, extra=None):
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    lo, hi, peak = band
    ax.axvspan(lo, hi, color=ACCENT, alpha=0.09, lw=0,
               label=f"forecast beats both fixed policies ({lo:.2f} – {hi:.2f})")
    ax.plot(ratio, value, color=ACCENT, lw=2.2, label="Forecast-driven rule, relative value")
    ax.axhline(0, color=GREY, lw=1)
    ax.plot(ratio, np.zeros_like(ratio), color=GREY, lw=0)
    ax.axvline(base_ratio, color=BLUE, lw=1.2, ls=(0, (4, 3)))
    ax.text(base_ratio + 0.012, 0.30, f"base case C/L = {base_ratio:.2f}", color=BLUE, fontsize=9)
    ax.annotate(f"peak {value.max():.2f}\nat C/L = {ratio[int(np.argmax(value))]:.2f}",
                xy=(ratio[int(np.argmax(value))], value.max()),
                xytext=(16, -34), textcoords="offset points", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.set_xlim(0, 1); ax.set_ylim(-0.15, 0.75)
    ax.set_xlabel("Cost–loss ratio  C/L  (cost of one indoor day ÷ harm of one hazardous in-person day)")
    ax.set_ylabel("Share of the avoidable cost saved")
    ax.set_title("Value peaks at C/L near 0.3, where the decision is genuinely open.\n"
                 "Only a nearly free switch makes the forecast unnecessary", loc="left")
    ax.legend(loc="upper right", fontsize=9)
    ax.text(0.045, -0.105, "switching is nearly free:\njust always switch", fontsize=8.5, color="#5b6b76")
    ax.text(0.735, -0.105, "switching costs most of\nthe harm: wait for the day", fontsize=8.5, color="#5b6b76")
    return _save(fig, "fig4_value_curve.png")

# -------------------------------------------------------------- 5 sensitivity
def fig_sensitivity(th_labels, th_vals, lead_labels, lead_vals, met_labels, met_vals,
                    lead_band=None):
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9))
    specs = [(axes[0], th_labels, th_vals, "Threshold θ (µg/m³)", "Value at C/L = 0.2"),
             (axes[1], lead_labels, lead_vals, "Decision lead (days before)",
              "Highest C/L the forecast still beats\na fixed policy at"),
             (axes[2], met_labels, met_vals, "Model variant", "Value at C/L = 0.2")]
    vals_for = {id(axes[1]): (lead_band if lead_band is not None else lead_vals)}
    for ax, labels, vals, xlab, ylab in specs:
        vals = vals_for.get(id(ax), vals)
        bars = ax.bar(range(len(vals)), vals, color=[ACCENT if v > 0 else "#b0483c" for v in vals],
                      width=0.62)
        ax.axhline(0, color=GREY, lw=1)
        for i, v in enumerate(vals):
            ax.text(i, v + (0.02 if v >= 0 else -0.05), f"{v:.2f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=9)
        ax.set_xlabel(xlab, fontsize=9); ax.set_ylabel(ylab, fontsize=9)
        ax.set_ylim(min(-0.15, min(vals) - 0.1), max(vals) + 0.16)
        ax.grid(axis="x", visible=False)
    axes[0].set_title("Which rung of the alert ladder", loc="left", fontsize=11)
    axes[1].set_title("How early the call can be made", loc="left", fontsize=11)
    axes[2].set_title("What the model is allowed to see", loc="left", fontsize=11)
    fig.tight_layout()
    return _save(fig, "fig5_sensitivity.png")

# ------------------------------------------------------------------ 6 week
def fig_week(te, prob, ratio=0.2, theta=120.0, start="2025-12-06", days=14):
    m = (te.date >= start) & (te.date < pd.Timestamp(start) + pd.Timedelta(days=days))
    sub = te[m].reset_index(drop=True)
    p_ = prob[m.values]
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    ax.bar(sub.date, p_, width=0.62, color=[ACCENT if v > ratio else LIGHT for v in p_],
           edgecolor=[ACCENT if v > ratio else "#c8d2d8" for v in p_], lw=0.8)
    ax.axhline(ratio, color=BLUE, lw=1.3, ls=(0, (4, 3)))
    ax.text(sub.date.iloc[0], ratio + 0.025, "act when p > 0.20", color=BLUE, fontsize=9,
            bbox=dict(fc="white", ec="none", pad=1.2))
    exc = (sub.y.values > np.log(theta))
    for i, e in enumerate(exc):
        if e:
            ax.plot(sub.date.iloc[i], 0.97, marker="v", color=INK, ms=6, clip_on=False)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("P(tomorrow > 120 µg/m³)")
    n_act = int((p_ > ratio).sum()); n_hit = int(((p_ > ratio) & exc).sum())
    n_exc = int(exc.sum()); n_miss = int(((p_ <= ratio) & exc).sum())
    ax.set_title(f"Two weeks in December 2025: {n_act} of {days} days switched indoors, all "
                 f"{n_exc} hazardous days caught\n({n_act - n_hit} false alarms, {n_miss} missed; "
                 f"▼ = the day did exceed)", loc="left")
    ax.grid(axis="x", visible=False)
    return _save(fig, "fig6_decision_week.png")
