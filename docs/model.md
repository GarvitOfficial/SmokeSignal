# Model documentation

Every symbol, equation and number here is produced by `src/pm25.py` and `run_all.py`. Nothing in this file is estimated by hand.

## 1. Notation

| symbol | meaning | unit |
| --- | --- | --- |
| $T$ | target day, the school day the decision is about | date |
| $t_0$ | decision time, 18:00 IST on the day before $T$ | clock time |
| $x_h$ | hourly PM2.5 at hour $h$ | µg/m³ |
| $y = \log\left(\frac{1}{24}\sum_{h \in T} x_h\right)$ | log of the 24 h mean PM2.5 over day $T$ | dimensionless (log µg/m³) |
| $\theta$ | exceedance threshold, 120 µg/m³ = AQI 300 | µg/m³ |
| $\mathbf{f}_T$ | feature vector measurable at $t_0$ | mixed, see §3 |
| $\hat y$ | point forecast of $y$ | log µg/m³ |
| $s_i$ | conformity score of calibration day $i$ | log µg/m³ |
| $p$ | forecast probability that $y > \log\theta$ | probability |
| $C$ | cost of switching one school day indoors | money or school-day equivalents |
| $L$ | harm of one hazardous in-person day | same units as $C$ |
| $r = C/L$ | cost-loss ratio | dimensionless |

## 2. Why the target is a log

PM2.5 is positive and right-skewed. Across the 1414 decision days the daily mean runs from 0.6 to 257 µg/m³ with a median of 68. Forecast errors behave multiplicatively: a miss of 20 µg/m³ at 40 µg/m³ is a badly wrong forecast, and the same 20 µg/m³ at 250 µg/m³ is a good one. On the log scale the error becomes additive and roughly homoscedastic, which is the assumption least squares needs, and intervals built on the log scale become multiplicative once exponentiated:

$$y = \log \bar x, \qquad \hat y = \mathbf{f}^\top\beta, \qquad \text{interval on } x = \exp(\hat y + s_{(i)}).$$

## 3. Features

All 15 are measurable at 18:00 on the day before the target day. Nothing from day $T$ enters the model.

| feature | definition | unit |
| --- | --- | --- |
| `l_lag1` | $\log$ of the 24 h mean ending at $t_0$ | log µg/m³ |
| `l_lag2` | $\log$ of the 24 h mean ending 24 h before that | log µg/m³ |
| `l_last6` | $\log$ of the 6 h mean ending at $t_0$ | log µg/m³ |
| `trend` | `l_last6` $-$ `l_lag1` | log µg/m³ |
| `wind` | mean wind speed over the 24 h ending at $t_0$ | km/h |
| `log_blh` | $\log$ of mean boundary layer height, same window | log m |
| `temp` | mean 2 m temperature, same window | °C |
| `rh` | mean relative humidity, same window | % |
| `log_rain` | $\log(1 + \text{total precipitation})$, same window | log mm |
| `wsin`, `wcos` | mean sine and cosine of wind direction, same window | dimensionless |
| `doy_sin1`, `doy_cos1`, `doy_sin2`, `doy_cos2` | first two annual harmonics of the target day's date | dimensionless |

Meteorology is deliberately taken from the past, not from the target day. An operator at 18:00 has the past day's weather and a numerical forecast for tomorrow; using the past 24 h is the conservative stand-in. The variant that uses the target day's own meteorology is reported as an upper bound (Brier 0.071 against 0.084, relative value 0.73 against 0.59), so true operational performance sits between the two.

## 4. Estimation

Standardise each feature with the training mean and standard deviation, centre $y$, and minimise

$$\hat\beta(\lambda) = \arg\min_\beta \; \|\mathbf{y} - \mathbf{Z}\beta\|_2^2 + \lambda\|\beta\|_2^2, \qquad \hat\beta = (\mathbf{Z}^\top\mathbf{Z} + \lambda \mathbf{I})^{-1}\mathbf{Z}^\top(\mathbf{y} - \bar y).$$

This is the posterior mean of $\beta$ under a Gaussian prior $\beta \sim N(0, \sigma^2/\lambda\,\mathbf{I})$. The problem is strictly convex, so the solution is unique and no seed is involved. With 603 training days and 15 features, plain least squares would fit seasonal noise. $\lambda$ is chosen from $\{0.3, 1, 3, 10, 30, 100, 300\}$ by six contiguous-month folds over the training period, so no fold tests on a month adjacent to a month it trained on in a different season. Fold A selects $\lambda = 30$, fold B selects $\lambda = 10$.

## 5. From a point forecast to a probability

Split conformal prediction, with the residuals of a held-out calibration winter as the conformity scores:

$$s_i = y_i - \hat y_i, \quad i = 1,\dots,n, \qquad n = 182.$$

For a new feature vector the predictive distribution is $\hat y + s$, with $s$ drawn uniformly from $\{s_i\}$. Then

$$p = \Pr(y > \log\theta) = \frac{1}{n}\sum_{i=1}^{n} \mathbb{1}\left[\hat y + s_i > \log\theta\right],$$

which is a conformal $p$-value: monotone decreasing in $\hat y$, bounded in $[0,1]$, and valid without any distributional assumption provided calibration and test days are exchangeable. A two-sided interval at level $1-\alpha$ is $\left[\hat y + s_{(\lfloor \alpha n/2 \rfloor)},\; \hat y + s_{(\lceil (1-\alpha/2)n \rceil)}\right]$. Empirical coverage is reported rather than assumed: 0.80 (fold A) and 0.78 (fold B) against a nominal 0.80, and 0.51 against a nominal 0.50.

## 6. The decision rule

One decision per day, two actions: keep the programme ($a = 0$) or move assembly and outdoor activity indoors ($a = 1$). Write $o = \mathbb{1}[y > \log\theta]$ for the outcome. The expected cost of each action, in units of $L$, is

$$R(a=0) = p \cdot 1, \qquad R(a=1) = r.$$

The rule that minimises expected cost is therefore

$$\text{act} \iff p > r = C/L,$$

which is the standard cost-loss result: the optimal probability threshold *is* the school's cost ratio. It needs no tuning and no training. A school with a cheap switch acts on weak evidence; a school that would lose a whole teaching day waits for near-certainty.

### 6.1 Closed-form check on the reported numbers

Let $p_1$ be the base rate of exceedance, $h$ the hit rate $\Pr[\text{act} \mid o=1]$, $f$ the false-alarm rate $\Pr[\text{act} \mid o=0]$, and $a = h p_1 + f(1-p_1)$ the act rate. The rule's expected cost per day is

$$E_{\text{rule}} = r\,a + p_1(1-h),$$

because it pays $r$ on every day it acts and $L$ on every hazardous day it misses. The fixed policies cost $E_{\text{never}} = p_1$ and $E_{\text{always}} = r$, so

$$\text{beats never} \iff r\,a < p_1 h, \qquad \text{beats always} \iff p_1(1-h) < r(1-a).$$

Fold A at $r = 0.2$: $p_1 = 0.2198$, $h = 0.900$ (36 of 40 hazardous days caught), $f = 0.303$, $a = 0.434$. Then

$$E_{\text{rule}} = 0.2(0.434) + 0.2198(0.100) = 0.1088,$$
$$0.2 \times 0.434 = 0.0868 < 0.2198 \times 0.900 = 0.1978 \quad(\text{beats never}),$$
$$0.2198 \times 0.100 = 0.0220 < 0.2 \times 0.566 = 0.1132 \quad(\text{beats always}).$$

These are the same inequalities the code evaluates numerically, which is why the two agree to four decimals.

### 6.2 Relative value

$$V(r) = \frac{\min(E_{\text{never}}, E_{\text{always}}) - E_{\text{rule}}}{\min(E_{\text{never}}, E_{\text{always}}) - E_{\text{perfect}}}, \qquad E_{\text{perfect}} = r\,p_1.$$

$V = 0$ means the forecast is worth no more than the better fixed policy; $V = 1$ means it is worth a perfect forecast. Fold A at $r = 0.2$: $V = (0.200 - 0.109)/(0.200 - 0.044) = 0.585$.

## 7. Brier score decomposition

For bins $k$ with mean forecast probability $\bar p_k$, observed frequency $\bar o_k$, share $n_k/n$ and base rate $\bar o$,

$$\text{BS} = \underbrace{\frac{1}{n}\sum_k n_k(\bar p_k - \bar o_k)^2}_{\text{reliability}} - \underbrace{\frac{1}{n}\sum_k n_k(\bar o_k - \bar o)^2}_{\text{resolution}} + \underbrace{\bar o(1-\bar o)}_{\text{uncertainty}}.$$

Fold A: reliability 0.015, resolution 0.102, uncertainty 0.171, so $\text{BS} = 0.015 - 0.102 + 0.171 = 0.084$. Almost all of the forecast's value comes from resolution, which is what a school needs: it separates the bad days from the good ones, and it does so while staying close to reliable.

## 8. Why the reported answer moves

* **Threshold.** The base rate $p_1$ is what makes the decision interesting. At 60 µg/m³, $p_1 = 0.80$, so "always switch" already costs only $r$ and a forecast adds almost nothing ($V = 0.01$). At 250 µg/m³ there is exactly one day above the threshold in 1414 decision days: a hit rate estimated from one event has a confidence interval wide enough to include "no skill", which is why the Stage III rung is reported as unvalidated rather than as a result.
* **Lead time.** Skill decays because the autocorrelation of $\log x$ falls with lag: persistence RMSE rises from 0.305 at one day to 0.432 at four, and the model's own RMSE from 0.249 to 0.360. The decision consequence is sharper than the RMSE consequence: the highest ratio at which the rule still beats a fixed policy falls from 0.90 to 0.45, so an expensive switch can no longer be justified two days out.
* **Features.** Removing meteorology raises RMSE from 0.249 to 0.273 but leaves decision value inside sampling error (0.59 against 0.62, paired bootstrap interval on the daily cost difference [-0.009, 0.020]). The information that matters is the current level, the trend and the season; the weather variables refine the timing of the turn.

## 9. When the model would mislead

1. **Peak days.** The input is a 0.4° reanalysis cell that smooths extreme nights. The point forecast shrinks peaks (figure 2), so a school that reads $\hat y$ as the expected concentration will under-prepare for the worst mornings. Use $p$, which is calibrated, not the level.
2. **Non-exchangeability.** The conformal guarantee assumes calibration and test days come from the same distribution. A winter with a new emissions source, a shifted crop-burning calendar or a policy shock breaks that. The coverage check is a retrospective audit, not a promise.
3. **Rare events.** Below a base rate of about 2%, 182 test days contain too few events to validate a probability, and the act rate collapses toward zero. That is exactly what happens at the Stage III rung, and it is why the recommendation stops there.
4. **Cost misspecification.** The rule is only as good as $r$. A school that understates the disruption of an indoor day switches too often; one that understates the harm switches too rarely. Getting $r$ wrong by a factor of two is cheap (at $r = 0.5$ instead of 0.2 the act rate falls from 43% to 15% and relative value from 0.59 to 0.58); getting it wrong by an order of magnitude is not.
5. **Single city, single cell.** Nothing here transfers to another city without refitting, and nothing here resolves variation inside Delhi.
