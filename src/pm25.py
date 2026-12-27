"""A calibrated 24 h PM2.5 forecast and a cost-loss decision rule for Delhi schools.

Definitions used throughout (all times Asia/Kolkata, IST):

    T            target day, i.e. the school day the decision is about.
    t0           decision time = T 00:00 - k days + h0 hours.
                 Base case k = 1, h0 = 18: decide at 18:00 the evening before.
    y            log of the 24 h mean PM2.5 over the calendar day T  (ug/m3).
    event        y > log(theta).  theta = 120 ug/m3 is the 24 h PM2.5 value at
                 which CPCB's sub-index reaches AQI 300, the GRAP Stage II trigger.

Nothing here is fitted at import time; every function is deterministic given the
shipped hourly extract, so the numbers in results/ regenerate exactly.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data", "raw")

THETA = 120.0          # ug/m3, 24 h mean  -> AQI 300, GRAP Stage II trigger
THETA_SEVERE = 250.0   # ug/m3, 24 h mean  -> AQI 400, GRAP Stage III trigger
BASE_DECISION_HOUR = 18
BASE_LEAD_DAYS = 1

MET = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
       "wind_direction_10m", "precipitation", "boundary_layer_height"]

# --------------------------------------------------------------------------- data
def load_hourly(site="delhi_center"):
    aq = pd.read_csv(os.path.join(DATA, f"pm25_{site}.csv"), parse_dates=["time"])
    met = pd.read_csv(os.path.join(DATA, "met_era5_delhi.csv"), parse_dates=["time"])
    df = aq.set_index("time").join(met.set_index("time"), how="inner")
    return df.sort_index()

def build_rows(df, decision_hour=BASE_DECISION_HOUR, lead_days=BASE_LEAD_DAYS,
               met_from_history=False):
    """One row per target day T.  Every feature is measurable at the decision time."""
    idx = df.index
    rows = []
    for T in pd.date_range(idx.min().normalize() + pd.Timedelta(days=lead_days + 1),
                           idx.max().normalize() - pd.Timedelta(days=1), freq="D"):
        t0 = T - pd.Timedelta(days=lead_days) + pd.Timedelta(hours=decision_hour)
        win = df.loc[T: T + pd.Timedelta(hours=23)]
        if len(win) != 24 or win["pm2_5"].isna().any():
            continue
        prev24 = df.loc[t0 - pd.Timedelta(hours=23): t0]
        prev24b = df.loc[t0 - pd.Timedelta(hours=47): t0 - pd.Timedelta(hours=24)]
        last6 = df.loc[t0 - pd.Timedelta(hours=5): t0]
        if (len(prev24) != 24 or len(prev24b) != 24 or len(last6) != 6
                or prev24["pm2_5"].isna().any() or prev24b["pm2_5"].isna().any()
                or last6["pm2_5"].isna().any()):
            continue
        met = prev24 if met_from_history else win
        if met[MET].isna().any().any():
            continue
        wdir = np.deg2rad(met["wind_direction_10m"].values)
        rows.append(dict(
            date=T, t0=t0, y=np.log(win["pm2_5"].mean()),
            level_24h=prev24["pm2_5"].mean(),
            l_lag1=np.log(prev24["pm2_5"].mean()),
            l_lag2=np.log(prev24b["pm2_5"].mean()),
            l_last6=np.log(last6["pm2_5"].mean()),
            trend=np.log(last6["pm2_5"].mean()) - np.log(prev24["pm2_5"].mean()),
            wind=met["wind_speed_10m"].mean(), blh=met["boundary_layer_height"].mean(),
            temp=met["temperature_2m"].mean(), rh=met["relative_humidity_2m"].mean(),
            rain=met["precipitation"].sum(),
            wsin=np.sin(wdir).mean(), wcos=np.cos(wdir).mean()))
    out = pd.DataFrame(rows)
    doy = out["date"].dt.dayofyear.values
    for k in (1, 2):
        out[f"doy_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        out[f"doy_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    out["log_blh"] = np.log(out["blh"].clip(lower=1))
    out["log_rain"] = np.log1p(out["rain"])
    return out

FULL = ["l_lag1", "l_lag2", "l_last6", "trend", "wind", "log_blh", "temp", "rh",
        "log_rain", "wsin", "wcos", "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2"]
NO_MET = ["l_lag1", "l_lag2", "l_last6", "trend", "doy_sin1", "doy_cos1",
          "doy_sin2", "doy_cos2"]

# -------------------------------------------------------------------------- model
def fit_ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    ybar = float(y.mean())
    beta = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - ybar))
    return dict(mu=mu, sd=sd, beta=beta, ybar=ybar)

def predict_ridge(m, X):
    return ((X - m["mu"]) / m["sd"]) @ m["beta"] + m["ybar"]

def blocked_cv_lambda(df, feats, lams=(0.3, 1, 3, 10, 30, 100, 300), n_blocks=6):
    """Choose lambda on contiguous month blocks, so no fold straddles a season edge."""
    df = df.sort_values("date")
    months = df["date"].dt.to_period("M")
    uniq = sorted(months.unique())
    edges = np.linspace(0, len(uniq), n_blocks + 1).astype(int)
    mse = {lam: [] for lam in lams}
    for b in range(n_blocks):
        te = months.isin(uniq[edges[b]:edges[b + 1]]).values
        if te.sum() < 60 or (~te).sum() < 200:
            continue
        for lam in lams:
            m = fit_ridge(df.loc[~te, feats].values, df.loc[~te, "y"].values, lam)
            mse[lam].append(np.mean((df.loc[te, "y"].values
                                     - predict_ridge(m, df.loc[te, feats].values)) ** 2))
    best = min(lams, key=lambda l: np.mean(mse[l]))
    return best, {str(k): float(np.mean(v)) for k, v in mse.items()}

# --------------------------------------------------------------------- evaluation
def conformal(pred_cal, y_cal):
    """Split-conformal residual pool: the empirical distribution of past errors."""
    return y_cal - pred_cal

def exceed_prob(pred, resid, theta=THETA):
    pred = np.atleast_1d(np.asarray(pred, float))
    thr = np.log(theta)
    return np.array([np.mean((p + resid) > thr) for p in pred])

def interval(pred, resid, level=0.80):
    a = (1 - level) / 2
    lo, hi = np.quantile(resid, [a, 1 - a])
    return np.exp(pred + lo), np.exp(pred + hi)

def scores(y, pred, p, theta=THETA):
    obs = (y > np.log(theta)).astype(float)
    bs = float(np.mean((p - obs) ** 2))
    base = float(obs.mean())
    bs_clim = float(np.mean((base - obs) ** 2))
    return dict(n=int(len(y)),
                rmse_log=float(np.sqrt(np.mean((y - pred) ** 2))),
                mae_log=float(np.mean(np.abs(y - pred))),
                rmse_ugm3=float(np.sqrt(np.mean((np.exp(y) - np.exp(pred)) ** 2))),
                brier=bs, base_rate=base, brier_clim=bs_clim,
                brier_skill_clim=float(1 - bs / bs_clim) if bs_clim > 0 else float("nan"))

def auc(y, p, theta=THETA):
    obs = (y > np.log(theta)).astype(int)
    if obs.sum() in (0, len(obs)):
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty_like(order, float)
    ranks[order] = np.arange(1, len(p) + 1)
    n1, n0 = obs.sum(), len(obs) - obs.sum()
    return float((ranks[obs == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def policy_cost(y, p, ratio, theta=THETA, rule="model"):
    """Expected cost in units of L, the harm of one hazardous school day."""
    obs = (y > np.log(theta)).astype(int)
    act = {"never": np.zeros(len(y), bool), "always": np.ones(len(y), bool),
           "oracle": obs.astype(bool)}.get(rule, p > ratio)
    total = ratio * act.sum() + ((1 - act) * obs).sum()
    return dict(total=float(total), per_day=float(total / len(y)),
                act_rate=float(act.mean()), misses=int(((1 - act) * obs).sum()))

def value_table(y, p, ratios):
    out = []
    for r in ratios:
        m = policy_cost(y, p, r)
        nv = policy_cost(y, p, r, rule="never")
        al = policy_cost(y, p, r, rule="always")
        orc = policy_cost(y, p, r, rule="oracle")
        ref = min(nv["total"], al["total"])
        gap = ref - orc["total"]
        out.append(dict(ratio=float(r), model=m["per_day"], never=nv["per_day"],
                        always=al["per_day"], oracle=orc["per_day"],
                        act_rate=m["act_rate"],
                        value=float((ref - m["total"]) / gap) if gap > 1e-12 else float("nan")))
    return pd.DataFrame(out)

def best_band(vt):
    """Range of cost-loss ratios where the model beats both always-act and never-act."""
    ok = vt[(vt.model < vt.never - 1e-12) & (vt.model < vt.always - 1e-12)]
    if len(ok) == 0:
        return (float("nan"), float("nan"), float("nan"))
    return (float(ok.ratio.min()), float(ok.ratio.max()),
            float(ok.loc[ok.value.idxmax(), "ratio"]))
