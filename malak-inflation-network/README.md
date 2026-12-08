# The Inflation Transmission Network

**DSA 6000 final project. Malak Amireh.**

## The question

When inflation hits, it does not hit everything at once. Energy spiked first in
2021, food followed, and shelter and services arrived last and left slowest.
That ordering suggests inflation has an internal structure: a shock to one
category propagates to others along particular routes, with particular delays.

This project measures that structure directly.

> **Which parts of the consumer economy transmit inflation, which absorb it,
> how did that change through the pandemic shock, and does knowing the
> structure help forecast inflation out of sample?**

Three hypotheses, fixed before estimation:

| | Hypothesis | Null |
|---|---|---|
| **H1** | Commodity driven categories (energy, food) are net transmitters of inflation; service categories are net receivers. | Net connectedness is unrelated to whether a category is a commodity or a service. |
| **H2** | System wide connectedness rose sharply during the 2020 to 2023 shock: inflation became more contagious. | Connectedness is flat over time. |
| **H3** | Categories the network identifies as net receivers gain more out of sample forecast accuracy from network chosen predictors than net transmitters do. | The gain is unrelated to network position. |

H3 is the one that can embarrass the project, which is why it is here. A
connectedness network is estimated in sample and will always look like
something. H3 forces it to do a job it cannot fake.

## Method

Diebold-Yilmaz connectedness (Diebold & Yilmaz 2012, 2014), the standard
approach to this question in macroeconomics:

1. Fit a VAR to the 33 category inflation series.
2. Invert to its moving average form.
3. Compute the **generalized** forecast error variance decomposition
   (Pesaran & Shin 1998). Generalized, not Cholesky: a Cholesky decomposition
   requires the analyst to pick an ordering of the variables and the answer
   changes if you reorder them. There is no defensible ordering of CPI
   categories, so an order invariant decomposition is the only honest choice.
4. Row normalize. Entry (i, j) is then the share of category i's forecast
   error variance explained by shocks to category j, and the off diagonal
   entries are a directed, weighted network.

From the normalized matrix: `FROM` is variance imported, `TO` is variance
exported, `NET = TO - FROM`, and the `TCI` (total connectedness index) is the
system wide average.

A dense VAR on 33 series needs more coefficients than 319 months can support,
so each equation is estimated by **LASSO**, following Demirer, Diebold, Liu &
Yilmaz (2018), who introduced that approach for exactly this problem. OLS is
reported alongside as a robustness check; it produces a visibly inflated TCI,
which is the overfitting the LASSO exists to prevent.

### Four decisions that change the answer

Most of the work was in catching problems that would have produced a
confident, wrong result.

**1. Duplicate measurement.** The two strongest edges in the first network
were owners' equivalent rent to rent of primary residence, and motor fuel to
fuel oil. Neither is transmission. BLS builds owners' equivalent rent from the
*same housing rent sample* it uses for tenant rent, so those two series are one
price measured twice, and that single artifact was enough to flip owners'
equivalent rent from a net receiver (which economics expects) into an apparent
net *transmitter*. They are merged. Motor fuel and fuel oil are **not** merged:
they are genuinely different products that share crude oil as an input, so
their co-movement is a real economic fact and belongs in the data, discussed
as a common input effect rather than silently removed.

**2. Non-stationarity.** Six categories fail an ADF test on raw monthly
inflation, and they are exactly the persistent services: owners' equivalent
rent, education, recreation, food away from home, water and sewer, personal
care services. The cause is not a unit root but a level shift, their inflation
stepped up in 2021 and has not come back. Subtracting each category's own
**trailing** 36 month mean leaves 34 of 34 stationary on both ADF and KPSS.
The window is strictly backward looking, so the transform stays legitimate
inside the forecasting exercise, where a centered trend would leak the future.

**3. Shared exposure versus transmission.** Every category responds to economy
wide forces, so two categories reacting to the same aggregate shock look
connected without anything passing between them. A specification with the
leading principal component projected out is reported alongside the main
result; the ranking is stable across both.

**4. Outliers.** April 2020 motor fuel alone can dominate a least squares VAR
equation. Changes are winsorized at six robust standard deviations, scaled by
the median absolute deviation so the threshold is not itself set by the
outliers, and clipped rather than dropped so the monthly lag structure stays
intact.

## Validating the estimator before trusting it

`validate.py` tests the machinery on simulated data where the true network is
known by construction. If the estimator cannot find a network that was planted
deliberately, nothing it says about the real economy should be believed.

| Check | What it proves |
|---|---|
| **Algebra** | Independent series decompose to the identity; every normalized row sums to one. |
| **Recovery** | On a planted upstream chain, `NET` ranks the known source first and the known sink last, and the recovered edges match the planted ones. |
| **Sparse** | With 30 series and 300 months, where a dense VAR would need 900 coefficients, LASSO still places all three planted hubs in the top three. |
| **Regime** | When transmission strength is doubled halfway through a sample, rolling TCI rises from 0.31 to 0.52. The estimator detects exactly the kind of break H2 looks for. |
| **Forecast** | End to end, with the network re-estimated inside each training window: the planted receivers gain 7.6 percent forecast accuracy, the planted source gains nothing (p = 0.41), and Spearman(NET, gain) is negative as H3 predicts. |

Every check is independently seeded, so results do not depend on what ran
before.

## Leakage discipline

This is where time series ML usually dies.

* Every predictor for month *t* is lagged by at least one month.
* Forecasts are walk forward on an expanding window; the model predicting a
  month saw only months before it. Data is never shuffled.
* **The network is re-estimated inside every training window.** Selecting
  transmitters once on the full sample and then "forecasting" with them would
  leak the answer into the predictors and make the exercise circular.
* The structural test (H3) classifies categories using the network **as it
  stood before the test period began**, so the outcome cannot inform the labels.
* A **random peer control** runs alongside: the same model with the same number
  of randomly chosen peers. If the network beats an own history baseline that
  could just mean more predictors help; beating the random control is what
  shows the network's *choice* of predictors carries the information.
* Per category p values are corrected with Benjamini-Hochberg. Testing 33
  categories guarantees some clear p < 0.05 by chance.

## Data

33 mutually exclusive CPI expenditure classes, monthly, February 2000 to
October 2026 (319 months), pulled from **FRED's public CSV endpoint, which
needs no API key** so anyone can reproduce the pull from a clean machine.
Exclusivity matters: if one series contained another they would share variance
by construction and the network would report arithmetic as transmission.

Three categories a wider study would include (motor vehicle insurance, motor
vehicle fees, car and truck rental) are not carried by FRED and are omitted;
they are narrow transport items.

## Results

**H1 holds.** Food (+0.25), Energy (+0.13) and Transport (+0.10) are net
transmitters. Food away from home, meaning restaurants, is the largest net
receiver at -0.35, importing 0.42 of its forecast error variance and exporting
0.07. Nine of ten groups have residual bootstrap intervals excluding zero.
Stable across LASSO vs OLS (Spearman 0.76), with the common factor projected
out (Spearman 0.92), and across two different ways of forming the groups.

**H2 holds conditionally.** System wide connectedness averaged 0.328 in the
calm 2011 to 2019 stretch, 0.399 through 2020 to 2023, and 0.424 in 2024 to
2026. Two caveats cut against the headline. The level depends heavily on the
window (0.72 at 36 months vs 0.35 at 96), so comparisons are valid only within
a window length, and at 36 months the pandemic effect disappears entirely.
And tightening outlier treatment from 6 to 2 robust standard deviations
shrinks the 2020 step from +0.147 to +0.070, so roughly half of it is spring
2020 extremes rather than a regime change. A real increase survives.

**H3 is rejected.** The network does not improve forecasts: mean gain between
-0.03% and +0.76% across six configurations, at most 3 of 33 categories
surviving FDR control, and net receivers gaining *less* than transmitters
(permutation p from 0.28 to 0.92). The pipeline is validated, so this is a
finding rather than a bug: monthly category inflation is close to
unforecastable beyond its own history.

**One narrower claim does survive.** Against a control using the same number
of randomly chosen peers, the network's choice wins 73 to 76 percent of the
time at one and three month horizons (binomial p = 0.0068 and 0.0023),
decaying to nothing by six months. The network has found real structure; that
structure is just too weak to pay for the parameters it costs.

## Files

| File | Contents |
|---|---|
| `data.py` | Series definitions, FRED pull with caching, transforms, stationarity report |
| `connectedness.py` | VAR and LASSO-VAR, generalized FEVD, connectedness measures, rolling windows, block bootstrap |
| `forecast.py` | Leakage safe walk forward forecasting, HLN corrected Diebold-Mariano, FDR control |
| `plots.py` | Figures |
| `validate.py` | The five simulation checks |
| `run_rolling.py`, `run_forecast.py` | Analysis drivers |

## Reproducing

```bash
pip install numpy pandas scikit-learn statsmodels matplotlib networkx
python validate.py          # prove the estimator works on known networks
python run_rolling.py       # rolling connectedness
python run_forecast.py      # the out of sample test
```

## References

Diebold, F. X. & Yilmaz, K. (2012). Better to give than to receive: predictive
directional measurement of volatility spillovers. *International Journal of
Forecasting* 28(1), 57-66.

Diebold, F. X. & Yilmaz, K. (2014). On the network topology of variance
decompositions. *Journal of Econometrics* 182(1), 119-134.

Pesaran, H. H. & Shin, Y. (1998). Generalized impulse response analysis in
linear multivariate models. *Economics Letters* 58(1), 17-29.

Demirer, M., Diebold, F. X., Liu, L. & Yilmaz, K. (2018). Estimating global
bank network connectedness. *Journal of Applied Econometrics* 33(1), 1-15.

Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the equality of
prediction mean squared errors. *International Journal of Forecasting* 13(2),
281-291.
