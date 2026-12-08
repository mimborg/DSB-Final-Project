"""
Does the transmission network actually carry information, or is it a picture?

A connectedness network is estimated in sample, so it will always look like
something. The only way to find out whether it describes a real mechanism is
to ask it to do a job it cannot fake: forecast inflation it has not seen.

For each category we compare three models that differ ONLY in which predictors
they are allowed to use:

    ar        the category's own past inflation
    network   own past inflation + past inflation of the k categories that the
              network identifies as its strongest transmitters
    kitchen   own past inflation + past inflation of k categories picked at
              random from the rest

The kitchen sink control is the part that makes this a real test. If "network"
beats "ar", that could just mean more predictors help. If "network" also beats
"kitchen", then it is the network's CHOICE of predictors that carries the
information, not their number.

Leakage discipline, which is where this kind of study usually dies:

  * every predictor for month t is lagged by at least one month
  * forecasts are walk forward on an expanding window; the model that predicts
    a month was fit only on months before it
  * THE NETWORK IS RE-ESTIMATED INSIDE EVERY TRAINING WINDOW. Selecting
    transmitters once on the full sample and then "forecasting" with them
    would leak the answer into the predictors, which would make the whole
    exercise circular. Each refit therefore re-runs the connectedness
    estimation on training data alone.
"""

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from connectedness import connectedness_from_data


# ------------------------------------------------------------------- the models

def make_model(kind: str = "ridge", seed: int = 42):
    """
    "ridge"  linear with an L2 penalty, standardized inputs. The default:
             with a handful of predictors and ~100 training rows it is stable,
             and it keeps the comparison about WHICH predictors are used.
    "rf"     random forest, for non-linear effects and to match the model
             class used elsewhere on this project.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30)))
    if kind == "rf":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                     max_features=0.5, random_state=seed, n_jobs=-1)
    raise ValueError(kind)


# ---------------------------------------------------------------- feature build

def own_features(y: pd.Series, lags: Sequence[int] = (1, 2, 3, 6, 12),
                 horizon: int = 1) -> pd.DataFrame:
    """
    The category's own history, for an `horizon` step ahead forecast.

    At horizon h every column is shifted by at least h, so a forecast for
    month t uses nothing published after month t - h. At h = 1 this is the
    usual one month ahead setup.
    """
    off = horizon - 1
    X = pd.DataFrame({f"own_lag{k}": y.shift(k + off) for k in lags})
    X["own_mean12"] = y.shift(horizon).rolling(12).mean()
    return X


def peer_features(Y: pd.DataFrame, peers: Sequence[str],
                  lags: Sequence[int] = (1, 2, 3), horizon: int = 1) -> pd.DataFrame:
    """Lagged inflation of other categories, shifted for the forecast horizon."""
    if not len(peers):
        return pd.DataFrame(index=Y.index)
    off = horizon - 1
    return pd.DataFrame({f"{p}_lag{k}": Y[p].shift(k + off)
                         for p in peers for k in lags})


def peers_from_network(c, target: str, k: int) -> list:
    """
    The k categories that send the most variance to `target`.

    Reads row `target` of the normalized GFEVD: the shares of target's own
    forecast error variance attributable to each other category.
    """
    row = c.theta.loc[target].drop(index=target)
    return row.sort_values(ascending=False).head(k).index.tolist()


def select_transmitters(Y_train: pd.DataFrame, target: str, k: int,
                        p: int = 2, H: int = 12, method: str = "ols") -> list:
    """Estimate the network on training data alone, then read off `target`'s sources."""
    return peers_from_network(
        connectedness_from_data(Y_train, p=p, H=H, method=method), target, k)


def refit_dates(Y: pd.DataFrame, test_start, test_end,
                refit_every: int = 12, min_train: int = 96) -> dict:
    """
    Map each refit block's first test month to the last month of training
    data available before it.
    """
    test_idx = Y.loc[test_start:test_end].index
    out = {}
    for i in range(0, len(test_idx), refit_every):
        block_start = test_idx[i]
        pos = Y.index.get_loc(block_start)
        if pos == 0:
            continue
        train_end = Y.index[pos - 1]
        if len(Y.loc[:train_end]) >= min_train:
            out[block_start] = train_end
    return out


def precompute_networks(Y: pd.DataFrame, test_start, test_end,
                        refit_every: int = 12, min_train: int = 96,
                        net_p: int = 2, net_H: int = 12,
                        net_method: str = "ols", verbose: bool = True) -> dict:
    """
    Estimate the network once per refit block, for reuse across every target.

    At a given refit date the network is a property of the whole panel, not of
    the category being forecast, so estimating it inside the per category loop
    would repeat identical work once per category. Precomputing keeps the
    leakage guarantee intact (each network still sees only its own training
    window) while making the study tractable.
    """
    nets = {}
    for block_start, train_end in refit_dates(Y, test_start, test_end,
                                              refit_every, min_train).items():
        try:
            nets[block_start] = connectedness_from_data(
                Y.loc[:train_end], p=net_p, H=net_H, method=net_method)
        except (RuntimeError, np.linalg.LinAlgError):
            continue
        if verbose:
            print(":", end="", flush=True)
    if verbose:
        print(f" {len(nets)} networks")
    return nets


# ------------------------------------------------------------------ walk forward

def walk_forward_three(Y: pd.DataFrame, target: str, test_start, test_end,
                       k: int = 3, model_kind: str = "ridge",
                       refit_every: int = 12, min_train: int = 96,
                       net_p: int = 2, net_H: int = 12, net_method: str = "ols",
                       seed: int = 42, networks: Optional[dict] = None,
                       horizon: int = 1) -> pd.DataFrame:
    """
    Produce aligned out of sample forecasts from all three models.

    Returns a DataFrame indexed by test month with columns
    y, ar, network, kitchen, naive, plus the transmitters chosen at each refit.
    """
    rng = np.random.default_rng(seed)
    y = Y[target].rename("target")
    X_own = own_features(y, horizon=horizon)

    test_idx = Y.loc[test_start:test_end].index
    preds = pd.DataFrame(index=test_idx, columns=["ar", "network", "kitchen"], dtype=float)
    chosen = {}

    others = [c for c in Y.columns if c != target]

    for i in range(0, len(test_idx), refit_every):
        block = test_idx[i:i + refit_every]
        train_end = Y.index[Y.index.get_loc(block[0]) - 1]
        Y_train = Y.loc[:train_end]
        if len(Y_train) < min_train:
            continue

        # --- network estimated on TRAINING DATA ONLY ---------------------
        net = networks.get(block[0]) if networks is not None else None
        if net is None:
            try:
                net = connectedness_from_data(Y_train, p=net_p, H=net_H,
                                              method=net_method)
            except (RuntimeError, np.linalg.LinAlgError):
                continue
        peers = peers_from_network(net, target, k)
        chosen[block[0]] = peers
        placebo = list(rng.choice(others, size=min(k, len(others)), replace=False))

        designs = {
            "ar": X_own,
            "network": X_own.join(peer_features(Y, peers, horizon=horizon)),
            "kitchen": X_own.join(peer_features(Y, placebo, horizon=horizon)),
        }

        for name, X in designs.items():
            data = X.join(y)
            tr = data.loc[:train_end].dropna()
            if len(tr) < min_train:
                continue
            model = make_model(model_kind, seed=seed).fit(tr[X.columns], tr["target"])
            te = data.loc[block, X.columns].dropna()
            if len(te):
                preds.loc[te.index, name] = model.predict(te)

    out = preds.join(y.rename("y")).join(y.shift(horizon).rename("naive"))
    out.attrs["transmitters"] = chosen
    return out.loc[test_start:test_end]


# -------------------------------------------------------------------- evaluation

def rmse(e) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(e, dtype=float)))))


def diebold_mariano(e_base, e_alt, h: int = 1, hln: bool = True):
    """
    Diebold-Mariano test of equal squared error loss, one sided for
    "alt forecasts better than base".

    Uses the Harvey, Leybourne & Newbold (1997) small sample correction and a
    Student t reference distribution. Without it the plain DM statistic over
    rejects badly in samples of the size used here (a few dozen months), which
    would mean claiming significant forecast gains that are not there.
    """
    d = np.square(np.asarray(e_base, float)) - np.square(np.asarray(e_alt, float))
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 8 or np.allclose(d.var(ddof=1), 0):
        return float("nan"), float("nan")

    # Newey-West style long run variance, needed when h > 1.
    gamma0 = d.var(ddof=1)
    lrv = gamma0
    for lag in range(1, h):
        cov = np.cov(d[lag:], d[:-lag], ddof=1)[0, 1]
        lrv += 2 * (1 - lag / h) * cov
    lrv = max(lrv, 1e-12)

    stat = d.mean() / np.sqrt(lrv / n)
    if hln:
        correction = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-9))
        stat *= correction
        return float(stat), float(1 - student_t.cdf(stat, df=n - 1))
    return float(stat), float(1 - norm.cdf(stat))


def evaluate_target(Y: pd.DataFrame, target: str, test_start, test_end, **kw) -> dict:
    """Forecast one category with all three models and score them on common months."""
    horizon = kw.get("horizon", 1)
    f = walk_forward_three(Y, target, test_start, test_end, **kw).dropna()
    if len(f) < 12:
        raise ValueError(f"only {len(f)} usable test months for {target}")

    e = {m: f.y - f[m] for m in ("ar", "network", "kitchen", "naive")}
    dm_net, p_net = diebold_mariano(e["ar"], e["network"], h=horizon)
    dm_kit, p_kit = diebold_mariano(e["kitchen"], e["network"], h=horizon)

    return {
        "n_test": len(f),
        "rmse_naive": rmse(e["naive"]),
        "rmse_ar": rmse(e["ar"]),
        "rmse_network": rmse(e["network"]),
        "rmse_kitchen": rmse(e["kitchen"]),
        "gain_vs_ar": 1 - rmse(e["network"]) / rmse(e["ar"]),
        "gain_vs_kitchen": 1 - rmse(e["network"]) / rmse(e["kitchen"]),
        "dm_vs_ar": dm_net, "p_vs_ar": p_net,
        "dm_vs_kitchen": dm_kit, "p_vs_kitchen": p_kit,
    }


def run_forecast_study(Y: pd.DataFrame, targets, test_start, test_end,
                       verbose: bool = True, share_networks: bool = True,
                       **kw) -> pd.DataFrame:
    """Run evaluate_target across categories, reporting any that are skipped."""
    if share_networks and "networks" not in kw:
        kw["networks"] = precompute_networks(
            Y, test_start, test_end,
            refit_every=kw.get("refit_every", 12),
            min_train=kw.get("min_train", 96),
            net_p=kw.get("net_p", 2), net_H=kw.get("net_H", 12),
            net_method=kw.get("net_method", "ols"), verbose=verbose)
    kw.pop("share_networks", None)

    rows, skipped = {}, {}
    for cat in targets:
        try:
            rows[cat] = evaluate_target(Y, cat, test_start, test_end, **kw)
        except (ValueError, KeyError) as exc:
            skipped[cat] = str(exc)
        if verbose:
            print(".", end="", flush=True)
    if verbose:
        print()
    for cat, why in skipped.items():
        print(f"   skipped {cat}: {why}")
    res = pd.DataFrame(rows).T
    res.index.name = "category"
    return res.sort_values("gain_vs_ar", ascending=False)


# ------------------------------------------------------- the structural question

def benjamini_hochberg(pvals: pd.Series, alpha: float = 0.05) -> pd.Series:
    """
    Benjamini-Hochberg false discovery rate control.

    Testing dozens of categories at once guarantees some will clear p < 0.05 by
    chance, so raw per category p values cannot be read as discoveries. This
    returns the adjusted (q) values.
    """
    p = pvals.dropna().sort_values()
    n = len(p)
    if n == 0:
        return pd.Series(dtype=float)
    q = (p.to_numpy() * n / np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]          # enforce monotonicity
    return pd.Series(np.minimum(q, 1.0), index=p.index).reindex(pvals.index)


def beats_random_peers(results: pd.DataFrame) -> dict:
    """
    Sign test: does the network pick better predictors than chance picks?

    This separates two claims that are easy to confuse. "Network beats an own
    history baseline" asks whether peer information helps at all. "Network
    beats the same number of RANDOM peers" asks a narrower and more
    interesting question: given that you are going to add k peers, does the
    network choose better ones than a coin flip would?

    The second can hold while the first fails, and that combination has a
    clear meaning: the network has located real structure, but the structure
    is too weak to pay for the extra parameters it costs.

    Under the null the network is no better than random, so each category is
    an independent coin flip, and the count of wins is binomial(n, 0.5).
    """
    from scipy.stats import binomtest

    d = results["gain_vs_kitchen"].dropna()
    wins = int((d > 0).sum())
    n = int(len(d))
    test = binomtest(wins, n, 0.5, alternative="greater")
    return {
        "wins": wins, "n": n, "win_rate": wins / n if n else float("nan"),
        "binomial_p": float(test.pvalue),
        "median_gain_vs_random": float(d.median()),
    }


def receivers_gain_more(results: pd.DataFrame, net: pd.Series,
                        n_perm: int = 10_000, seed: int = 42) -> dict:
    """
    The structural hypothesis: categories the network calls net RECEIVERS
    should gain more from network predictors than net transmitters do.

    A receiver is by definition one whose variance is largely imported, so if
    the network is real, knowing its sources should help predict it. A
    transmitter is driven by its own shocks, so peers should add little.

    Tested two ways: Spearman correlation between NET and forecast gain
    (expected negative), and a permutation test on the gap in mean gain
    between the two halves.
    """
    from scipy.stats import spearmanr

    df = results.join(net.rename("net")).dropna(subset=["gain_vs_ar", "net"])
    rho, rho_p = spearmanr(df["net"], df["gain_vs_ar"])

    receivers = df.loc[df.net < 0, "gain_vs_ar"].to_numpy(float)
    transmitters = df.loc[df.net > 0, "gain_vs_ar"].to_numpy(float)

    # Always return the same keys so callers never have to guess which
    # variant of this dict they were handed.
    out = {
        "n_receivers": len(receivers),
        "n_transmitters": len(transmitters),
        "mean_gain_receivers": float(receivers.mean()) if len(receivers) else float("nan"),
        "mean_gain_transmitters": float(transmitters.mean()) if len(transmitters) else float("nan"),
        "difference": float("nan"),
        "permutation_p": float("nan"),
        "spearman_rho": float(rho),
        "spearman_p": float(rho_p),
        "null_distribution": np.array([]),
        "note": "",
    }
    if len(receivers) < 2 or len(transmitters) < 2:
        out["note"] = "too few categories on one side for the group test"
        return out

    observed = receivers.mean() - transmitters.mean()
    pooled = np.concatenate([receivers, transmitters])
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        s = rng.permutation(pooled)
        null[i] = s[:len(receivers)].mean() - s[len(receivers):].mean()

    out["difference"] = float(observed)
    out["permutation_p"] = float((np.sum(null >= observed) + 1) / (n_perm + 1))
    out["null_distribution"] = null
    return out
