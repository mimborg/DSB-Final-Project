"""
H2: Flexible-price categories are easier to forecast with outside economic data
than sticky-price categories.

For every CPI category we forecast next month's inflation with two models that
are identical except for their inputs:

    baseline  -- the category's own past inflation only
    full      -- own past inflation + outside economic data from FRED

improvement = 1 - RMSE(full) / RMSE(baseline)
    > 0  outside data helped (0.10 = 10% lower forecast error)
    < 0  outside data hurt (extra noisy inputs can make forecasts worse)

Null hypothesis: improvement is the same for flexible and sticky categories.
Alternative (one-sided): improvement is larger for flexible categories.

Leakage rules (the main thing that goes wrong in time-series ML):
  * every feature for month t uses data from month t-1 or earlier (.shift(k), k >= 1)
  * forecasts are walk-forward: the model predicting a month was only trained on
    months before it; data is never shuffled
"""

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu, norm

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------- 1. features
def fred_transforms(fred):
    '''
    Turn raw FRED levels into the quantities that matter for inflation:
      oil_chg, ppi_chg   monthly % change (log difference x 100)
      unemployment_rate, fed_funds_rate   level
      unrate_chg, fedfunds_chg            monthly change in percentage points
    '''
    return pd.DataFrame({
        "oil_chg": np.log(fred["oil_price"]).diff() * 100,
        "ppi_chg": np.log(fred["ppi_commodities"]).diff() * 100,
        "unemployment_rate": fred["unemployment_rate"],
        "unrate_chg": fred["unemployment_rate"].diff(),
        "fed_funds_rate": fred["fed_funds_rate"],
        "fedfunds_chg": fred["fed_funds_rate"].diff(),
    })


def make_features(changes, ext, category, own_lags=(1, 2, 3, 6, 12), ext_lags=(1, 2, 3)):
    '''
    Build the design matrices for one category.

    Row t = the month being predicted. Every column is shifted by at least 1,
    so it only uses information available before month t.

    Returns (X_base, X_full, y).
    '''
    y = changes[category].rename("target")

    own = pd.DataFrame({f"own_lag{k}": y.shift(k) for k in own_lags})
    own["own_mean12"] = y.shift(1).rolling(12).mean()

    ext = ext.reindex(changes.index)
    outside = pd.DataFrame({f"{col}_lag{k}": ext[col].shift(k)
                            for col in ext.columns for k in ext_lags})

    return own, own.join(outside), y


# ---------------------------------------------------------------- 2. models
def make_model(kind="rf", seed=42):
    '''
    "rf"    random forest: the main ML model; captures non-linear effects
    "ridge" linear regression with a penalty: robustness check / simpler benchmark
    '''
    if kind == "rf":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                     max_features=0.5, random_state=seed, n_jobs=-1)
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    raise ValueError(kind)


def walk_forward(X, y, test_start, test_end, model_kind="rf", refit_every=12, min_train=60):
    '''
    Expanding-window forecasts. For each block of `refit_every` test months, train on
    every complete row BEFORE the block, then predict the block.
    Returns a Series of predictions for test months (NaN where inputs are missing).
    '''
    data = X.join(y)
    test_idx = data.loc[test_start:test_end].index
    preds = pd.Series(np.nan, index=test_idx, name="pred")

    for i in range(0, len(test_idx), refit_every):
        block = test_idx[i:i + refit_every]
        train = data.loc[:block[0]].iloc[:-1].dropna()      # strictly before the block
        if len(train) < min_train:
            raise ValueError(f"only {len(train)} training rows before {block[0]:%Y-%m}")
        model = make_model(model_kind).fit(train[X.columns], train["target"])

        test = data.loc[block, X.columns].dropna()
        if len(test):
            preds.loc[test.index] = model.predict(test)
    return preds


# ---------------------------------------------------------------- 3. evaluation
def rmse(err):
    return float(np.sqrt(np.mean(np.square(err))))


def diebold_mariano(err_base, err_full):
    '''
    Diebold-Mariano test (1-step-ahead, squared-error loss).
    One-sided p-value for "full model forecasts better than baseline".
    '''
    d = np.square(err_base) - np.square(err_full)
    stat = d.mean() / np.sqrt(d.var(ddof=1) / len(d))
    return float(stat), float(1 - norm.cdf(stat))


def evaluate_category(changes, ext, category, test_start, test_end, model_kind="rf", **kw):
    '''Forecast one category with both models and compare. Returns a dict of metrics.'''
    X_base, X_full, y = make_features(changes, ext, category)
    p_base = walk_forward(X_base, y, test_start, test_end, model_kind, **kw)
    p_full = walk_forward(X_full, y, test_start, test_end, model_kind, **kw)

    # compare on the same months only
    df = pd.DataFrame({"y": y, "base": p_base, "full": p_full,
                       "naive": y.shift(1)}).loc[test_start:test_end].dropna()
    e_base, e_full, e_naive = df.y - df.base, df.y - df.full, df.y - df.naive
    dm, dm_p = diebold_mariano(e_base, e_full)

    return {
        "n_test": len(df),
        "rmse_naive": rmse(e_naive),
        "rmse_base": rmse(e_base),
        "rmse_full": rmse(e_full),
        "improvement": 1 - rmse(e_full) / rmse(e_base),
        "dm_stat": dm,
        "dm_p": dm_p,
    }


def run_h2(changes, fred, labels, test_start, test_end, model_kind="rf", verbose=True, **kw):
    '''
    Run evaluate_category for every labeled category.
    Categories without enough training history are skipped and reported.
    '''
    ext = fred_transforms(fred)
    rows, skipped = {}, {}
    for cat in labels:
        try:
            rows[cat] = evaluate_category(changes, ext, cat, test_start, test_end, model_kind, **kw)
        except ValueError as e:
            skipped[cat] = str(e)
        if verbose:
            print(".", end="", flush=True)
    if verbose:
        print()
    for cat, why in skipped.items():
        print(f"Skipped {cat}: {why}")

    res = pd.DataFrame(rows).T
    res.index.name = "category"
    res["label"] = pd.Series(labels)
    return res.sort_values("improvement", ascending=False)


# ---------------------------------------------------------------- 4. hypothesis test
def group_test(results, n_perm=10_000, seed=42):
    '''
    H2 test: is the improvement from outside data larger for flexible than sticky categories?
      mannwhitney_p   one-sided rank test (doesn't assume normality; small samples)
      permutation_p   one-sided: shuffle the sticky/flexible labels, recompute the
                      difference in mean improvement, count how often it's at least as big
    '''
    flex = results.loc[results.label == "flexible", "improvement"].to_numpy(float)
    stick = results.loc[results.label == "sticky", "improvement"].to_numpy(float)
    observed = flex.mean() - stick.mean()

    pooled = np.concatenate([flex, stick])
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(pooled)
        null[i] = p[:len(flex)].mean() - p[len(flex):].mean()

    return {
        "mean_improvement_flexible": flex.mean(),
        "mean_improvement_sticky": stick.mean(),
        "difference": observed,
        "mannwhitney_p": mannwhitneyu(flex, stick, alternative="greater").pvalue,
        "permutation_p": (np.sum(null >= observed) + 1) / (n_perm + 1),
        "null_distribution": null,
    }


def summary_by_group(results, alpha=0.05):
    '''Per-group summary: mean/median improvement, how often outside data helped at all,
    and how many categories improved significantly (Diebold-Mariano p < alpha).'''
    g = results.assign(helped=results.improvement > 0, significant=results.dm_p < alpha)
    return g.groupby("label").agg(
        n=("improvement", "size"),
        mean_improvement=("improvement", "mean"),
        median_improvement=("improvement", "median"),
        share_helped=("helped", "mean"),
        n_significant=("significant", "sum"),
    )


# ---------------------------------------------------------------- 5. interpretation
def feature_importance(changes, fred, category, train_end, model_kind="rf"):
    '''
    Fit the full random forest on data up to train_end and return its feature importances:
    which inputs did the model lean on for this category?
    '''
    _, X_full, y = make_features(changes, fred_transforms(fred), category)
    data = X_full.join(y).loc[:train_end].dropna()
    model = make_model(model_kind).fit(data[X_full.columns], data["target"])
    return pd.Series(model.feature_importances_, index=X_full.columns).sort_values(ascending=False)
