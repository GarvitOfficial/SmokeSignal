# SmokeSignal

A 24-hour PM2.5 forecast for Delhi that ends in one decision a school can act on: it cuts the Brier score 32% against persistence and closes 59% of the gap between a fixed policy and a perfect forecast. **[Live demo →](https://garvitbhardwaj.dev/SmokeSignal/)** · [Source](https://github.com/GarvitOfficial/SmokeSignal)

Built for the Global Mathematical Modeling & Innovation Challenge, submitted 27 December 2026.

[![live demo](https://img.shields.io/badge/demo-live-brightgreen)](https://garvitbhardwaj.dev/SmokeSignal/)
![python](https://img.shields.io/badge/python-3.10-blue)
![reproduce](https://img.shields.io/badge/reproduce-one%20command-brightgreen)
![licence](https://img.shields.io/badge/licence-MIT-blue)

![The site: the decision rule, the two forecast numbers, and the value curve that sets the threshold](demo.png)

Cities now have to make a binary decision from an uncertain air-quality forecast: keep tomorrow as planned, or move the day indoors. Almost nobody writes down the two numbers that decision depends on, which are the chance that tomorrow is hazardous and the ratio between what switching costs and what a hazardous day costs. So the call gets made by feel, or too late, or every day.

SmokeSignal supplies both numbers. It forecasts the probability that tomorrow's 24-hour mean PM2.5 clears a regulatory threshold, then converts that probability into a rule with a single parameter: act when the probability exceeds the ratio of the cost of switching to the harm of a hazardous day. The ratio is the decision-maker's to set; the model's job is to make the probability honest enough to use.

The model is validated on **Delhi**, because Delhi is a place where the alert thresholds, the school measures attached to each stage, and a multi-year public record are all published and dated, which is what makes a forecast testable. Nothing in the machinery is Delhi-specific. Swap the threshold, the cost ratio and the forecast inputs, and the same pipeline answers the same question for another city.

![Value of the forecast as a function of the cost-loss ratio](figures/fig4_value_curve.png)

## The decision

At 18:00 every evening a school in Delhi has to decide how tomorrow runs: the normal programme, or assembly and outdoor sport moved indoors. Delhi's Graded Response Action Plan makes the stakes concrete. At **AQI 301-400 (Stage II, "Very Poor")** schools are advised to move morning assemblies and outdoor programmes indoors and to restrict outdoor sport. From **AQI 401 (Stage III, "Severe")** classes up to Class V must run in hybrid mode; at Stage IV the same applies to Classes VI to IX and XI ([CAQM, revised GRAP schedule, 29 September 2026](https://caqm.nic.in/FileUploadDomain/WebsiteDocument/GRAP/GRAP%20Schedule/01fcdebf-83e1-4cfe-bc0c-d0b1470a4d4e.pdf)).

Waiting for the official order means reacting on the morning itself. Switching every day throws away the programme for no reason. So the question is narrow and quantitative:

> Given a forecast for tomorrow, what probability of exceeding the threshold justifies switching?

The answer is a threshold on probability, and it comes from the school's own costs, not from the weather.

| quantity | symbol | unit | value used here |
| --- | --- | --- | --- |
| decision time | $t_0$ | clock time (IST) | 18:00 on day $T-1$ |
| target | $y$ | $\log$ of 24 h mean PM2.5 over day $T$ | µg/m³, log scale |
| threshold | $\theta$ | 24 h mean PM2.5 | 120 µg/m³ (= AQI 300) |
| cost of switching one day | $C$ | money, or school-day equivalents | free parameter |
| harm of one hazardous in-person day | $L$ | same units as $C$ | 1 by normalisation |
| cost-loss ratio | $r = C/L$ | dimensionless | 0.20 in the base case |

Two rungs of the same rule are reported: the Stage II rung at $\theta = 120$ µg/m³, and the Stage III rung at $\theta = 250$ µg/m³ (= AQI 400, where primary classes go hybrid).

## Result

Tested on the winters of 2024/25 and 2025/26, each forecast made the evening before. Fold A calibrates on winter 2024/25 and tests on winter 2025/26; fold B swaps them, so no number below is a single lucky season.

| | model (A / B) | persistence (A / B) | monthly climatology (A / B) |
| --- | --- | --- | --- |
| RMSE, log 24 h mean | **0.249 / 0.235** | 0.305 / 0.315 | 0.401 / 0.411 |
| Brier score, P(> 120 µg/m³) | **0.084 / 0.101** | 0.123 / 0.132 | 0.190 / 0.206 |
| AUC | **0.937 / 0.919** | 0.856 / 0.858 | 0.485 / 0.435 |
| 80% interval coverage | 0.80 / 0.78 | — | — |

The forecast cuts the Brier score by 32% against persistence and by 56% against climatology, and its 80% intervals cover the truth 80% of the time, so the probabilities it feeds the decision rule are honest.

At the base cost ratio of 0.20 the rule switches 43% of winter days indoors and costs **0.109** per day in units of $L$, against 0.220 for never switching, 0.200 for always switching, and 0.044 for a perfect forecast. That closes **59% of the gap** between the best fixed policy and a perfect forecast. A paired bootstrap over test days puts the saving against never switching at 0.111 per day, 95% interval [0.059, 0.163], and against always switching at 0.091, interval [0.066, 0.113].

![Forecasts across one winter](figures/fig2_forecast_track.png)

## The model

```mermaid
flowchart LR
    A[Open-Meteo CAMS<br/>hourly PM2.5] --> C[Decision rows<br/>one per target day]
    B[Open-Meteo ERA5<br/>hourly meteorology] --> C
    C --> D[Features at 18:00<br/>lagged levels, trend,<br/>wind, boundary layer,<br/>temperature, humidity, rain,<br/>season harmonics]
    D --> E[Ridge regression<br/>on log PM2.5<br/>lambda by blocked CV]
    E --> F[Point forecast<br/>log 24 h mean]
    F --> G[Split-conformal residuals<br/>from the calibration winter]
    G --> H[P tomorrow exceeds 120<br/>= share of residual draws<br/>above the threshold]
    H --> I[Act iff P > C/L]
    I --> J[Indoor day / normal day]
```

Why each piece is there:

* **Log target.** PM2.5 is positive and right-skewed, and forecast errors are multiplicative (a 20% miss matters the same at 40 and at 200 µg/m³). Modelling $\log y$ makes the error additive and the intervals multiplicative.
* **Ridge, not a black box.** With 15 features and roughly 600 training days, an ordinary least squares fit would be unstable across seasons. Ridge adds $\lambda\|\beta\|^2$, with $\lambda$ chosen by six contiguous-month folds so no fold straddles a season boundary. Closed form, no tuning noise, no random seeds.
* **Conformal residuals.** The predictive distribution is the point forecast plus the empirical distribution of last winter's errors. That gives a distribution-free coverage guarantee under exchangeability, and it converts a point forecast into exactly what the decision needs: a probability. Coverage is checked, not assumed (0.80 and 0.78 against a nominal 0.80).
* **Cost-loss rule.** Minimising expected cost $r\cdot\mathbb{1}[\text{act}] + \mathbb{1}[\text{exceed}]\cdot\mathbb{1}[\text{not act}]$ over the forecast probability gives the rule *act iff $p > r$*. The derivation, the closed-form conditions for the rule to beat both fixed policies, and the Brier decomposition are in [docs/model.md](docs/model.md).

![Reliability and Brier decomposition](figures/fig3_calibration.png)

## Sensitivity: what changes the answer

Four things were varied. The figures and every number behind them are in `results/metrics.json`.

**1. The alert threshold, which moves the answer more than anything else.** Value at $r = 0.2$:

| threshold | AQI equivalent | winter base rate | relative value | act rate |
| --- | --- | --- | --- | --- |
| 60 µg/m³ | Moderate | 80% | 0.01 | 99% |
| 90 µg/m³ | Poor | 46% | 0.26 | 80% |
| **120 µg/m³** | **300 (Stage II)** | **22%** | **0.59** | **43%** |
| 150 µg/m³ | ~325 | 10% | 0.55 | 16% |
| 200 µg/m³ | ~360 | 1.5% | -0.07 | 1% |
| 250 µg/m³ | 400 (Stage III) | 0.1% | -0.13 | 0% |

This is the finding worth carrying out of the entry. At the Moderate rung the event is so common that the forecast is pointless, so the correct policy is to switch every day. At the Stage III rung there is exactly one day above the threshold in 1414 decision days, so a probability estimated there cannot be validated at all, and a rule that acts on 1% of days does worse than never acting. **The forecast earns its keep only on the middle rungs, and the middle rungs are exactly where the Stage II guidance sits.** A school that wants to automate the Stage III decision needs a station record, not this model.

**2. The cost ratio, which is the school's own parameter.** Value peaks at 0.66 when $C/L = 0.32$, the range where the decision is genuinely open: the event happens on 22% of winter days, so a switch costing a third of the harm is neither obviously worth it nor obviously not. The rule beats both fixed policies for every ratio from 0.01 to 0.90, and the two ends of that band say what to do without a forecast at all. Below $r \approx 0.05$ switching is nearly free, so switch every day. Above $r \approx 0.9$ the switch costs almost the whole harm, so it is not worth a forecast, only a same-day decision.

**3. How early the call can be made.** A costly switch needs a short lead: the highest ratio at which the forecast still beats a fixed policy falls from 0.90 one day ahead, to 0.54 two days ahead, to 0.45 four days ahead. The Brier score degrades in step (0.084 to 0.137). Beyond two days the forecast still helps with cheap switches and stops being worth it for expensive ones.

**4. What the model is allowed to see.** Replacing the past 24 h of meteorology with the meteorology of the target day itself, an upper bound that stands in for a good numerical weather forecast, improves the Brier score from 0.084 to 0.071 and value from 0.59 to 0.73. Dropping meteorology entirely costs 11% of the Brier score, and the decision value moves from 0.59 to 0.62, a difference the 182-day test set cannot resolve: a paired bootstrap puts the change in cost per day at 0.006 with a 95% interval of [-0.009, 0.020]. The recommendation does not depend on the weather inputs. They sharpen the forecast; they do not create it.

![Sensitivity panels](figures/fig5_sensitivity.png)

![Two weeks of decisions](figures/fig6_decision_week.png)

## Recommendation

Set the school's own cost ratio $r = C/L$ once, as the disruption of an indoor day divided by the harm of one hazardous in-person day. Then:

* If $r$ is around 0.2, the plausible range for moving assembly and sport indoors, **switch whenever the evening forecast puts the chance of exceeding 120 µg/m³ above 0.2**. That switches about 43% of winter days, catches 90% of hazardous days, and closes 59% of the gap between a fixed policy and a perfect forecast. Below $r = 0.05$, stop forecasting and switch every day. Above $r = 0.6$, switch only when the same-day reading already exceeds the threshold.
* Do not use this rule for the Stage III decision (online classes at AQI 400). The event is too rare for a 24-hour model to be validated on it, and a school should follow the CAQM order instead.

## Limitations

* **The input is a reanalysis, not a monitor.** The PM2.5 series is CAMS at 0.4°, one cell for all of Delhi, and it smooths peaks: the highest daily mean in the whole extract is 257 µg/m³ (10 January 2025) and the highest hourly value 370, where monitors at Delhi's worst sites read higher still on the worst nights. Every skill number here is therefore an upper bound on what a station-based system would achieve, and the Stage III rung cannot be studied with this data at all.
* **Meteorology is not a real forecast.** The operational model uses the previous 24 hours of weather, which understates what a numerical weather forecast provides; the upper-bound variant uses the target day's meteorology, which overstates it. The truth sits between the two, and both are reported.
* **Costs are normalised, not monetised.** $C$ and $L$ are expressed in a ratio, so the model does not claim a rupee value for a child's exposure. A school has to supply $r$.
* **Two test winters.** Four seasons of data, two of them held out. That is enough to compare models, not enough to estimate a return period for extreme episodes.
* **The model is a forecasting aid, not a medical one.** It predicts a city-scale daily mean; it says nothing about a specific child, indoor air, or filtration.

## Reproduce

```bash
pip install -r requirements.txt
python3 run_all.py        # about 15 s, writes results/ and figures/
```

`./reproduce.sh` runs the same two steps and prints the headline numbers for both folds at the end.

To check one reported number: after the run, `results/metrics.json` has `folds.A.model.brier = 0.0838` and `folds.A.coverage80 = 0.7967`. The same numbers appear if you open `notebook.ipynb` and run the first code cell; the notebook uses the identical functions from `src/pm25.py`.

The inputs are shipped, so no download is needed: `data/raw/` holds the hourly extracts, and `data/raw/SOURCES.json` records the exact request URLs. To refetch from scratch, `python3 fetch_data.py` (public API, no key, no account).

Environment: Python 3.10.12, numpy 2.2.6, pandas 2.3.3, matplotlib 3.10.9. Random seed 20261227, used only for the bootstrap.

## Data and credits

* PM2.5 and PM10, hourly, 2022-01-01 to 2026-12-21: [Open-Meteo air-quality API](https://open-meteo.com/en/docs/air-quality-api), CAMS global reanalysis.
* Temperature, humidity, wind, precipitation, boundary layer height, hourly, same period: [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api), ERA5.
* Thresholds and school measures: CPCB National Air Quality Index breakpoints (PM2.5 24 h: 91-120 µg/m³ = AQI 201-300, 121-250 = 301-400, 251-380 = 401-500); CAQM revised GRAP schedule, 29 September 2026.
* Methods: ridge regression (Hoerl and Kennard, 1970); split conformal prediction (Vovk et al., 2005; Angelopoulos and Bates, 2021); cost-loss and relative economic value (Richardson, 2000); Brier score decomposition (Murphy, 1973).

## Tech stack

Python 3.10 with numpy, pandas and matplotlib, plus a static HTML page for the write-up. Ridge regression, split conformal prediction and the cost-loss rule are written out in `src/pm25.py`; no model is trained outside the repository, and no API key is needed to reproduce any number.

## Layout

```
├── data/raw/            shipped hourly extracts + the request URLs
├── fetch_data.py        refetch the data (not needed to reproduce results)
├── src/pm25.py          data assembly, ridge, conformal, scoring, cost-loss
├── src/figures.py       every figure
├── run_all.py           one command: all numbers, all figures
├── notebook.ipynb       the same pipeline, cell by cell
├── results/             metrics.json and tables.md
├── docs/model.md        derivations and the decision rule
└── figures/             the six figures used here
```

MIT licensed.
