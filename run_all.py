"""Reproduce every number and figure in this repository.

    python3 run_all.py

Writes results/metrics.json, results/tables.md and figures/*.png.
Deterministic: the only randomness is the seeded bootstrap for the confidence
intervals, and the inputs are the shipped hourly extracts in data/raw/.
"""
import json, os
import numpy as np
import pandas as pd
import src.pm25 as p

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)

RATIOS = np.round(np.arange(0.01, 1.00, 0.01), 2)
BASE_RATIO = 0.20          # cost of switching one day / harm of one hazardous day
SEED = 20261227
FOLD = {"A": dict(cal=("2024-10-01", "2025-03-31"), test=("2025-10-01", "2026-03-31"),
                  name="calibrated winter 2024/25, tested winter 2025/26"),
        "B": dict(cal=("2025-10-01", "2026-03-31"), test=("2024-10-01", "2025-03-31"),
                  name="calibrated winter 2025/26, tested winter 2024/25")}

def rows_operational():
    """M1: every feature is measurable at the decision time (met from the past 24 h)."""
    return p.build_rows(p.load_hourly(), met_from_history=True)

def rows_upper():
    """M2: upper bound; past met replaced by met over the target window."""
    return p.build_rows(p.load_hourly(), met_from_history=False)

def evaluate(rows, fold, feats=None, theta=p.THETA):
    feats = feats or p.FULL
    f = FOLD[fold]
    tr = rows[rows.date < f["cal"][0]]
    ca = rows[(rows.date >= f["cal"][0]) & (rows.date <= f["cal"][1])]
    te = rows[(rows.date >= f["test"][0]) & (rows.date <= f["test"][1])]
    lam, _ = p.blocked_cv_lambda(tr, feats)
    m = p.fit_ridge(tr[feats].values, tr.y.values, lam)
    resid = p.conformal(p.predict_ridge(m, ca[feats].values), ca.y.values)
    pred = p.predict_ridge(m, te[feats].values)
    prob = p.exceed_prob(pred, resid, theta)
    out = dict(lam=lam, n_train=int(len(tr)), n_cal=int(len(ca)), n_test=int(len(te)),
               model=p.scores(te.y.values, pred, prob, theta),
               auc=p.auc(te.y.values, prob, theta),
               test_start=str(te.date.min().date()), test_end=str(te.date.max().date()))
    lo, hi = p.interval(pred, resid, 0.80)
    out["coverage80"] = float(np.mean((np.exp(te.y.values) >= lo) & (np.exp(te.y.values) <= hi)))
    lo5, hi5 = p.interval(pred, resid, 0.50)
    out["coverage50"] = float(np.mean((np.exp(te.y.values) >= lo5) & (np.exp(te.y.values) <= hi5)))
    pers_pred, pers_resid = te.l_lag1.values, p.conformal(ca.l_lag1.values, ca.y.values)
    pers_prob = p.exceed_prob(pers_pred, pers_resid, theta)
    out["persistence"] = p.scores(te.y.values, pers_pred, pers_prob, theta)
    out["persistence"]["auc"] = p.auc(te.y.values, pers_prob, theta)
    clim = float(tr[tr.date.dt.month == 12].y.mean())
    clim_prob = p.exceed_prob(np.full(len(te), clim), resid, theta)
    out["climatology"] = p.scores(te.y.values, np.full(len(te), clim), clim_prob, theta)
    out["climatology"]["auc"] = p.auc(te.y.values, clim_prob, theta)
    out["brier_skill_vs_persistence"] = float(1 - out["model"]["brier"] / out["persistence"]["brier"])
    out["rmse_improvement_vs_persistence"] = float(1 - out["model"]["rmse_log"] / out["persistence"]["rmse_log"])
    vt = p.value_table(te.y.values, prob, RATIOS)
    vt["persistence_rule"] = [p.policy_cost(te.y.values, pers_prob, r)["per_day"] for r in RATIOS]
    out["value_table"] = vt
    out["band"] = p.best_band(vt)
    i = (vt.ratio - BASE_RATIO).abs().idxmin()
    out["at_base_ratio"] = dict(ratio=float(vt.loc[i, "ratio"]), model=float(vt.loc[i, "model"]),
                                never=float(vt.loc[i, "never"]), always=float(vt.loc[i, "always"]),
                                oracle=float(vt.loc[i, "oracle"]),
                                persistence_rule=float(vt.loc[i, "persistence_rule"]),
                                act_rate=float(vt.loc[i, "act_rate"]), value=float(vt.loc[i, "value"]))
    out["_te"], out["_prob"], out["_pred"], out["_resid"] = te, prob, pred, resid
    return out

def bootstrap(te, prob, ratio=BASE_RATIO, theta=p.THETA, n=4000, seed=SEED):
    rng = np.random.default_rng(seed)
    obs = (te.y.values > np.log(theta)).astype(int)
    act = (prob > ratio).astype(int)
    cost = ratio * act + (1 - act) * obs
    d_never, d_always = obs - cost, ratio - cost
    idx = rng.integers(0, len(obs), size=(n, len(obs)))
    return dict(mean_vs_never=float(d_never.mean()),
                ci_vs_never=[float(np.quantile(d_never[idx].mean(1), .025)),
                             float(np.quantile(d_never[idx].mean(1), .975))],
                mean_vs_always=float(d_always.mean()),
                ci_vs_always=[float(np.quantile(d_always[idx].mean(1), .025)),
                              float(np.quantile(d_always[idx].mean(1), .975))],
                n=n, seed=seed)

def headline():
    rows = rows_operational()
    res = {"data": dict(rows=int(len(rows)), first=str(rows.date.min().date()),
                        last=str(rows.date.max().date())),
           "theta": p.THETA, "theta_severe": p.THETA_SEVERE, "folds": {}}
    res["base_rates"] = {str(int(th)): dict(
        winter=float((rows[rows.date.dt.month.isin([10, 11, 12, 1, 2, 3])].y > np.log(th)).mean()),
        all_year=float((rows.y > np.log(th)).mean()))
        for th in (60, 90, 120, 150, 200, 250)}
    for k in ("A", "B"):
        r = evaluate(rows, k)
        r["bootstrap"] = bootstrap(r["_te"], r["_prob"])
        res["folds"][k] = r
    return res, rows

def sensitivity(rows_op, rows_up, folds):
    S = {}
    S["cost_loss"] = {k: {"ratio": r["value_table"].ratio.tolist(),
                          "value": r["value_table"].value.tolist(),
                          "model": r["value_table"].model.tolist(),
                          "never": r["value_table"].never.tolist(),
                          "always": r["value_table"].always.tolist(),
                          "act_rate": r["value_table"].act_rate.tolist(),
                          "persistence_rule": r["value_table"].persistence_rule.tolist(),
                          "band": r["band"]} for k, r in folds.items()}
    S["threshold"] = {}
    for th in (60, 90, 120, 150, 200, 250):
        e = evaluate(rows_op, "A", theta=th)
        S["threshold"][str(int(th))] = dict(base_rate=e["model"]["base_rate"], brier=e["model"]["brier"],
                                            brier_pers=e["persistence"]["brier"], auc=e["auc"],
                                            band=e["band"], value_at_base=e["at_base_ratio"]["value"],
                                            act_rate=e["at_base_ratio"]["act_rate"])
    S["lead"] = {}
    for k in (1, 2, 3, 4):
        rk = p.build_rows(p.load_hourly(), lead_days=k, met_from_history=True)
        e = evaluate(rk, "A")
        S["lead"][str(k)] = dict(rmse=e["model"]["rmse_log"], rmse_pers=e["persistence"]["rmse_log"],
                                 brier=e["model"]["brier"], brier_pers=e["persistence"]["brier"],
                                 auc=e["auc"], band=e["band"],
                                 value_at_base=e["at_base_ratio"]["value"],
                                 act_rate=e["at_base_ratio"]["act_rate"])
    S["met_provenance"] = {}
    for name, r_, feats in (("M1_past_met", rows_op, p.FULL), ("M2_target_met", rows_up, p.FULL),
                            ("no_met", rows_op, p.NO_MET)):
        e = evaluate(r_, "A", feats=feats)
        S["met_provenance"][name] = dict(rmse=e["model"]["rmse_log"], brier=e["model"]["brier"],
                                         auc=e["auc"], band=e["band"],
                                         value_at_base=e["at_base_ratio"]["value"])
    return S

def make_figures(res, rows_op):
    import src.figures as F
    a = res["folds"]["A"]
    hourly = p.load_hourly()
    F.fig_seasonality(hourly)
    F.fig_forecast(a["_te"], a["_pred"], a["_resid"])
    F.fig_calibration(a["_te"].y.values, a["_prob"],
                      model_brier=a["model"]["brier"], pers_brier=a["persistence"]["brier"])
    vt = a["value_table"]
    F.fig_value(vt.ratio.values, vt.value.values, vt.model.values, vt.never.values,
                vt.always.values, a["band"])
    th = res["sensitivity"]["threshold"]; ld = res["sensitivity"]["lead"]; mp = res["sensitivity"]["met_provenance"]
    F.fig_sensitivity(list(th.keys()), [v["value_at_base"] for v in th.values()],
                      [k + "d" for k in ld.keys()], [v["value_at_base"] for v in ld.values()],
                      ["M1\noperational", "M2 upper\nbound", "no met"],
                      [mp["M1_past_met"]["value_at_base"], mp["M2_target_met"]["value_at_base"],
                       mp["no_met"]["value_at_base"]],
                      lead_band=[v["band"][1] for v in ld.values()])
    F.fig_week(a["_te"], a["_prob"])
    print("wrote figures")

def write_tables(res):
    a, b = res["folds"]["A"], res["folds"]["B"]
    lines = ["# Reported numbers", "",
             "Regenerated by `python3 run_all.py`. Fold A: " + FOLD["A"]["name"] + ".",
             "Fold B: " + FOLD["B"]["name"] + ".", "",
             "## Headline (fold A / fold B)", "",
             "| quantity | model | persistence | climatology |", "| --- | --- | --- | --- |"]
    for key, lab, fmt in (("rmse_log", "RMSE of log 24 h mean", "{:.3f}"),
                          ("brier", "Brier score, P(>120 µg/m³)", "{:.3f}")):
        lines.append(f"| {lab} | {fmt.format(a['model'][key])} / {fmt.format(b['model'][key])} "
                     f"| {fmt.format(a['persistence'][key])} / {fmt.format(b['persistence'][key])} "
                     f"| {fmt.format(a['climatology'][key])} / {fmt.format(b['climatology'][key])} |")
    lines.append(f"| AUC | {a['auc']:.3f} / {b['auc']:.3f} | {a['persistence']['auc']:.3f} / "
                 f"{b['persistence']['auc']:.3f} | {a['climatology']['auc']:.3f} / {b['climatology']['auc']:.3f} |")
    lines.append(f"| 80% interval coverage | {a['coverage80']:.2f} / {b['coverage80']:.2f} | — | — |")
    lines += ["", "## Decision cost per winter day, in units of L (fold A)", "",
              "| C/L | forecast rule | persistence rule | never act | always act | perfect forecast | act rate |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    vt = a["value_table"]
    for r in (0.05, 0.10, 0.20, 0.30, 0.50, 0.75):
        row = vt.iloc[(vt.ratio - r).abs().argmin()]
        lines.append(f"| {row.ratio:.2f} | {row.model:.3f} | {row.persistence_rule:.3f} | {row.never:.3f} "
                     f"| {row.always:.3f} | {row.oracle:.3f} | {row.act_rate:.0%} |")
    lines += ["", "## Sensitivity (fold A, value at C/L = 0.2)", "",
              "| change | value | act rate |", "| --- | --- | --- |"]
    for k, v in res["sensitivity"]["threshold"].items():
        lines.append(f"| threshold {k} µg/m³ | {v['value_at_base']:.3f} | {v['act_rate']:.0%} |")
    for k, v in res["sensitivity"]["lead"].items():
        lines.append(f"| decide {k} day(s) ahead | {v['value_at_base']:.3f} | {v['act_rate']:.0%} |")
    for k, v in res["sensitivity"]["met_provenance"].items():
        lines.append(f"| {k} | {v['value_at_base']:.3f} | — |")
    open(os.path.join(RES, "tables.md"), "w").write("\n".join(lines) + "\n")
    print("wrote results/tables.md")

if __name__ == "__main__":
    res, rows_op = headline()
    res["sensitivity"] = sensitivity(rows_op, rows_upper(), res["folds"])
    clean = {k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                 if isinstance(v, dict) else v) for k, v in res.items()}
    clean["folds"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                      for k, v in res["folds"].items()}
    for k in clean["folds"]:
        clean["folds"][k]["value_table"] = "see results/tables.md"
    with open(os.path.join(RES, "metrics.json"), "w") as f:
        json.dump(clean, f, indent=1, default=float)
    print("wrote results/metrics.json")
    make_figures(res, rows_op)
    write_tables(res)

