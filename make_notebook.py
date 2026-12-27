"""Build notebook.ipynb from the same functions run_all.py uses, then execute it."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# SmokeSignal: should tomorrow's school day go indoors?

**Run the next cell on its own and it prints the numbers quoted in the README.** Nothing else needs to be run, and nothing needs to be downloaded: the hourly extracts are in `data/raw/`.

The notebook imports the same functions `run_all.py` uses, so the notebook and the command-line run cannot disagree.""")

code("""import json, numpy as np, pandas as pd
from IPython.display import Image, display
import src.pm25 as p
import run_all as R

res, rows = R.headline()
a, b = res["folds"]["A"], res["folds"]["B"]
print(f"decision days: {res['data']['rows']}   {res['data']['first']} to {res['data']['last']}")
for k, f in (("A", a), ("B", b)):
    print(f"fold {k}: RMSE(log) {f['model']['rmse_log']:.4f}  Brier {f['model']['brier']:.4f}  "
          f"AUC {f['auc']:.4f}  coverage80 {f['coverage80']:.4f}  "
          f"value at C/L=0.2 {f['at_base_ratio']['value']:.4f}")
print(f"persistence fold A: RMSE {a['persistence']['rmse_log']:.4f}  Brier {a['persistence']['brier']:.4f}")
print(f"cost per day at C/L=0.2, fold A: rule {a['at_base_ratio']['model']:.4f}  "
      f"never {a['at_base_ratio']['never']:.4f}  always {a['at_base_ratio']['always']:.4f}  "
      f"perfect {a['at_base_ratio']['oracle']:.4f}")""")

md("""## The data

Hourly PM2.5 from the CAMS global reanalysis and hourly meteorology from ERA5, both through the Open-Meteo API. One row per decision day: at 18:00 we look at the last 24 hours and forecast the 24 hours that follow, which contains tomorrow's school day.""")

code("""hourly = p.load_hourly()
daily = hourly.pm2_5.resample("D").mean()
print(f"hourly rows: {len(hourly)}   daily max: {daily.max():.1f} ug/m3 on {daily.idxmax().date()}")
print(f"decision rows: {len(rows)}   share above 120 ug/m3 in winter: "
      f"{(rows[rows.date.dt.month.isin([10,11,12,1,2,3])].y > np.log(120)).mean():.3f}")
import src.figures as F
F.fig_seasonality(hourly)
display(Image(filename="figures/fig1_seasonality.png"))""")

md("""## The model

Ridge regression on the log of the 24 h mean, 15 features measurable at 18:00, then split-conformal residuals from a held-out winter to turn the point forecast into a probability. The derivation is in `docs/model.md`.""")

code("""lam, cv = p.blocked_cv_lambda(rows[rows.date < R.FOLD["A"]["cal"][0]], p.FULL)
print("lambda chosen by blocked CV:", lam)
print({k: round(v, 4) for k, v in cv.items()})
display(Image(filename="figures/fig2_forecast_track.png"))""")

md("""## Validation: does the probability mean what it says?

Brier score against two baselines, and empirical coverage of the conformal intervals.""")

code("""tbl = pd.DataFrame({
    "model": [a["model"]["rmse_log"], a["model"]["brier"], a["auc"], a["coverage80"]],
    "persistence": [a["persistence"]["rmse_log"], a["persistence"]["brier"], a["persistence"]["auc"], np.nan],
    "climatology": [a["climatology"]["rmse_log"], a["climatology"]["brier"], a["climatology"]["auc"], np.nan]},
    index=["RMSE log", "Brier", "AUC", "80% coverage"])
print(tbl.round(3))
display(Image(filename="figures/fig3_calibration.png"))""")

md("""## The decision rule

Minimising $r\\cdot\\mathbb{1}[\\text{act}] + \\mathbb{1}[\\text{exceed}]\\cdot\\mathbb{1}[\\text{not act}]$ over the forecast probability gives *act iff $p > C/L$*. The table below is cost per winter day in units of $L$; the last column is relative value against a perfect forecast.""")

code("""vt = a["value_table"]
show = vt[(vt.ratio * 100).round().astype(int).isin([5, 10, 20, 30, 50, 75])]
print(show[["ratio", "model", "persistence_rule", "never", "always", "oracle", "act_rate", "value"]].round(3).to_string(index=False))
print("band where the rule beats both fixed policies:", [round(x, 2) for x in a["band"]])
bs = a["bootstrap"]
print(f"paired bootstrap, saving vs never-act {bs['mean_vs_never']:.3f} "
      f"[{bs['ci_vs_never'][0]:.3f}, {bs['ci_vs_never'][1]:.3f}]")
display(Image(filename="figures/fig4_value_curve.png"))
display(Image(filename="figures/fig6_decision_week.png"))""")

md("""## Sensitivity

The three changes that could move the answer: the alert threshold, how early the call is made, and which inputs the model may see.""")

code("""res["sensitivity"] = R.sensitivity(rows, R.rows_upper(), res["folds"])
for name in ("threshold", "lead", "met_provenance"):
    print(name)
    print(pd.DataFrame(res["sensitivity"][name]).T.round(3).to_string())
display(Image(filename="figures/fig5_sensitivity.png"))""")

md("""## What this does not do

Read section 9 of `docs/model.md` before using the rule. In one line: the input is a smoothed 0.4 degree reanalysis, so use the probability and not the level, do not extend the rule to the Stage III rung, and do not move it to another city without refitting.""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["language_info"] = {"name": "python"}
nbf.write(nb, "notebook.ipynb")
print("wrote notebook.ipynb")
