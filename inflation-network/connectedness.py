"""
Diebold-Yilmaz connectedness for the inflation transmission network.

The question this module answers: when inflation surprises one CPI category,
how much of the forecast error variance of every OTHER category does that
shock eventually explain? Summed up the right way, those shares form a
directed, weighted network of inflation transmission.

Method (Diebold & Yilmaz 2012, 2014):

    1. Fit a VAR(p) to the N category inflation series.
    2. Invert it to its moving average form, y_t = sum_h Psi_h e_{t-h}.
    3. Compute the GENERALIZED forecast error variance decomposition
       (Pesaran & Shin 1998). "Generalized" matters: the usual Cholesky
       decomposition needs the analyst to pick an ordering of the variables,
       and the answer changes if you reorder them. We have no defensible
       ordering of CPI categories, so an order invariant decomposition is
       the only honest choice.
    4. Row normalize so each category's shares sum to one, then read the
       off diagonal entries as the network.

Connectedness measures that fall out of the normalized matrix theta:

    FROM_i = sum_{j != i} theta_ij     share of i's variance imported from others
    TO_j   = sum_{i != j} theta_ij     variance j exports to everyone else
    NET_j  = TO_j - FROM_j             > 0 net transmitter, < 0 net receiver
    TCI    = mean_i FROM_i             system wide connectedness, in [0, 1]

With N categories a dense VAR(p) needs N*(N*p + 1) coefficients, which is far
more than ~320 monthly observations can support once N passes about 15. For the
full category set we therefore estimate each VAR equation by LASSO, following
Demirer, Diebold, Liu & Yilmaz (2018), who introduced exactly this approach to
make connectedness tractable in high dimensions.

References
----------
Diebold, F. X. & Yilmaz, K. (2012). Better to give than to receive: predictive
    directional measurement of volatility spillovers. International Journal of
    Forecasting 28(1), 57-66.
Diebold, F. X. & Yilmaz, K. (2014). On the network topology of variance
    decompositions. Journal of Econometrics 182(1), 119-134.
Pesaran, H. H. & Shin, Y. (1998). Generalized impulse response analysis in
    linear multivariate models. Economics Letters 58(1), 17-29.
Demirer, M., Diebold, F. X., Liu, L. & Yilmaz, K. (2018). Estimating global
    bank network connectedness. Journal of Applied Econometrics 33(1), 1-15.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- VAR fitting

def _stack_lags(Y: np.ndarray, p: int):
    """
    Build the regression arrays for a VAR(p).

    Y is (T, N), rows ordered oldest to newest.

    Returns
    -------
    X : (T - p, N * p) design matrix. Column block l holds y_{t-l-1}.
    Z : (T - p, N) the contemporaneous values being explained.
    """
    T, N = Y.shape
    if T <= p:
        raise ValueError(f"need more than {p} observations, got {T}")
    X = np.column_stack([Y[p - l - 1:T - l - 1] for l in range(p)])
    Z = Y[p:]
    return X, Z


@dataclass
class VARFit:
    """A fitted VAR(p): coefficient matrices, residual covariance, diagnostics."""
    A: np.ndarray            # (p, N, N); A[l] multiplies y_{t-l-1}
    Sigma: np.ndarray        # (N, N) residual covariance
    resid: np.ndarray        # (T - p, N)
    p: int
    names: Optional[Sequence[str]] = None
    n_nonzero: Optional[int] = None   # LASSO only: retained coefficients
    intercept: Optional[np.ndarray] = None   # (N,), needed to regenerate paths

    @property
    def N(self) -> int:
        return self.A.shape[1]

    def is_stable(self) -> bool:
        """
        True if every root of the companion matrix lies inside the unit circle.

        An explosive VAR has no convergent moving average form, so its variance
        decomposition is meaningless. Always check this before trusting output.
        """
        N, p = self.N, self.p
        companion = np.zeros((N * p, N * p))
        companion[:N] = np.hstack([self.A[l] for l in range(p)])
        if p > 1:
            companion[N:, :-N] = np.eye(N * (p - 1))
        return bool(np.max(np.abs(np.linalg.eigvals(companion))) < 1.0)


def fit_var_ols(Y: np.ndarray, p: int = 2, names=None) -> VARFit:
    """
    Equation by equation OLS with an intercept. Appropriate when N is small
    relative to T (roughly N * p < T / 10).
    """
    Y = np.asarray(Y, dtype=float)
    X, Z = _stack_lags(Y, p)
    T_eff, N = Z.shape

    Xi = np.column_stack([np.ones(T_eff), X])
    beta, *_ = np.linalg.lstsq(Xi, Z, rcond=None)      # (1 + N*p, N)
    resid = Z - Xi @ beta

    coef = beta[1:].T                                   # (N, N*p)
    A = np.stack([coef[:, l * N:(l + 1) * N] for l in range(p)])

    dof = max(T_eff - (N * p + 1), 1)
    Sigma = (resid.T @ resid) / dof
    return VARFit(A=A, Sigma=Sigma, resid=resid, p=p, names=names,
                  intercept=beta[0].copy())


def fit_var_lasso(Y: np.ndarray, p: int = 2, names=None,
                  n_alphas: int = 40, cv_splits: int = 5,
                  seed: int = 0) -> VARFit:
    """
    Equation by equation LASSO, for the high dimensional case.

    Each equation is selected by time series cross validation (contiguous
    expanding folds, never shuffled) so the penalty is not chosen using
    future data. Predictors are standardized inside the pipeline; the
    returned coefficients are back transformed to the original scale.

    The residual covariance is computed from the LASSO residuals, which keeps
    the contemporaneous correlation structure that the GFEVD needs.
    """
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import TimeSeriesSplit

    Y = np.asarray(Y, dtype=float)
    X, Z = _stack_lags(Y, p)
    T_eff, N = Z.shape

    mu_x, sd_x = X.mean(0), X.std(0)
    sd_x[sd_x == 0] = 1.0
    Xs = (X - mu_x) / sd_x

    coef = np.zeros((N, N * p))
    resid = np.zeros((T_eff, N))
    intercepts = np.zeros(N)
    splitter = TimeSeriesSplit(n_splits=cv_splits)

    for i in range(N):
        z = Z[:, i]
        model = LassoCV(alphas=n_alphas, cv=splitter, random_state=seed,
                        max_iter=20000, n_jobs=-1).fit(Xs, z - z.mean())
        coef[i] = model.coef_ / sd_x                    # back to original units
        intercept = z.mean() - coef[i] @ mu_x
        intercepts[i] = intercept
        resid[:, i] = z - (X @ coef[i] + intercept)

    A = np.stack([coef[:, l * N:(l + 1) * N] for l in range(p)])

    # Degrees of freedom: count only the coefficients LASSO kept.
    n_nonzero = int(np.sum(coef != 0))
    dof = max(T_eff - max(n_nonzero // N, 1) - 1, 1)
    Sigma = (resid.T @ resid) / dof
    return VARFit(A=A, Sigma=Sigma, resid=resid, p=p, names=names,
                  n_nonzero=n_nonzero, intercept=intercepts)


def select_lag_order(Y: np.ndarray, max_p: int = 6, criterion: str = "bic") -> int:
    """
    Pick p by AIC or BIC, comparing every candidate on the SAME sample
    (all fits start at max_p) so the scores are commensurable.
    """
    Y = np.asarray(Y, dtype=float)
    T, N = Y.shape
    scores = {}
    for p in range(1, max_p + 1):
        X, Z = _stack_lags(Y, p)
        X, Z = X[max_p - p:], Z[max_p - p:]            # common sample
        Xi = np.column_stack([np.ones(len(Z)), X])
        beta, *_ = np.linalg.lstsq(Xi, Z, rcond=None)
        resid = Z - Xi @ beta
        T_eff = len(Z)
        Sigma = (resid.T @ resid) / T_eff
        sign, logdet = np.linalg.slogdet(Sigma)
        if sign <= 0:
            continue
        k = N * N * p
        penalty = 2 * k / T_eff if criterion == "aic" else np.log(T_eff) * k / T_eff
        scores[p] = logdet + penalty
    if not scores:
        return 1
    return min(scores, key=scores.get)


# ------------------------------------------------------- variance decomposition

def vma(A: np.ndarray, H: int) -> np.ndarray:
    """
    Moving average matrices Psi_0 .. Psi_{H-1} from the VAR coefficients.

    Psi_0 = I,  Psi_h = sum_{l=1}^{min(h,p)} A_l Psi_{h-l}
    """
    p, N, _ = A.shape
    Psi = np.zeros((H, N, N))
    Psi[0] = np.eye(N)
    for h in range(1, H):
        acc = np.zeros((N, N))
        for l in range(1, min(h, p) + 1):
            acc += A[l - 1] @ Psi[h - l]
        Psi[h] = acc
    return Psi


def gfevd(fit: VARFit, H: int = 12, normalize: bool = True) -> np.ndarray:
    """
    Generalized forecast error variance decomposition at horizon H.

    Entry (i, j) is the share of the H step ahead forecast error variance of
    variable i attributable to shocks in variable j:

        theta_ij = [ sum_h (e_i' Psi_h Sigma e_j)^2 / sigma_jj ]
                   / [ sum_h  e_i' Psi_h Sigma Psi_h' e_i ]

    Because generalized shocks are not orthogonal these rows do not sum to one
    as they stand, so with normalize=True each row is rescaled to sum to one.
    That rescaling is what makes the entries readable as shares of variable i's
    variance, and it is the standard Diebold-Yilmaz convention.
    """
    Psi = vma(fit.A, H)
    Sigma = fit.Sigma
    sigma_jj = np.diag(Sigma).copy()
    sigma_jj[sigma_jj <= 0] = np.nan

    PsiSigma = Psi @ Sigma                              # (H, N, N)
    num = np.sum(PsiSigma ** 2, axis=0) / sigma_jj      # broadcast over columns
    den = np.einsum('hij,jk,hlk->hil', Psi, Sigma, Psi)
    den = np.sum(np.diagonal(den, axis1=1, axis2=2), axis=0)   # (N,)

    theta = num / den[:, None]
    theta = np.nan_to_num(theta, nan=0.0, posinf=0.0, neginf=0.0)

    if normalize:
        rows = theta.sum(axis=1, keepdims=True)
        rows[rows == 0] = 1.0
        theta = theta / rows
    return theta


# ---------------------------------------------------------- connectedness table

@dataclass
class Connectedness:
    """Connectedness measures derived from a normalized GFEVD matrix."""
    theta: pd.DataFrame      # rows receive FROM columns
    from_: pd.Series         # share of own variance imported
    to: pd.Series            # variance exported to others
    net: pd.Series           # to - from_
    tci: float               # system wide, in [0, 1]

    def ranked(self) -> pd.DataFrame:
        """Categories ordered from strongest net transmitter to strongest net receiver."""
        return (pd.DataFrame({"to": self.to, "from": self.from_, "net": self.net})
                .sort_values("net", ascending=False))

    def edges(self, top_n: Optional[int] = None, min_weight: float = 0.0) -> pd.DataFrame:
        """
        Off diagonal entries as a directed edge list, source -> target.

        An edge source -> target carries the share of target's forecast error
        variance that shocks to source explain.
        """
        t = self.theta
        e = (t.stack().rename("weight").reset_index()
             .rename(columns={t.index.name or "level_0": "target",
                              t.columns.name or "level_1": "source"}))
        e.columns = ["target", "source", "weight"]
        e = e[e.target != e.source]
        e = e[e.weight >= min_weight].sort_values("weight", ascending=False)
        if top_n is not None:
            e = e.head(top_n)
        return e[["source", "target", "weight"]].reset_index(drop=True)


def connectedness(fit: VARFit, H: int = 12, names=None) -> Connectedness:
    """Fitted VAR -> connectedness table."""
    names = list(names or fit.names or [f"v{i}" for i in range(fit.N)])
    theta = gfevd(fit, H=H)
    df = pd.DataFrame(theta, index=names, columns=names)
    df.index.name, df.columns.name = "to_category", "from_category"

    off = df.values.copy()
    np.fill_diagonal(off, 0.0)
    from_ = pd.Series(off.sum(axis=1), index=names, name="from")
    to = pd.Series(off.sum(axis=0), index=names, name="to")
    return Connectedness(theta=df, from_=from_, to=to,
                         net=(to - from_).rename("net"),
                         tci=float(from_.mean()))


def connectedness_from_data(Y: pd.DataFrame, p: int = 2, H: int = 12,
                            method: str = "ols", **kw) -> Connectedness:
    """Convenience wrapper: DataFrame of inflation series -> connectedness."""
    fitter = {"ols": fit_var_ols, "lasso": fit_var_lasso}[method]
    fit = fitter(Y.to_numpy(float), p=p, names=list(Y.columns), **kw)
    if not fit.is_stable():
        raise RuntimeError(
            "fitted VAR is explosive, its variance decomposition is undefined; "
            "try a smaller p, a longer window, or method='lasso'"
        )
    return connectedness(fit, H=H, names=list(Y.columns))


def aggregate_connectedness(conn: Connectedness, mapping: dict,
                            order: Optional[Sequence[str]] = None) -> Connectedness:
    """
    Collapse a category level decomposition to economic groups.

    A node link diagram of 33 categories with long names is unreadable, and
    the structure worth seeing (energy to goods to services) lives at the
    group level anyway. Detail stays in the ranked table and the full heatmap.

    Each row of the normalized matrix sums to one, so averaging the rows
    belonging to a group and then summing columns within groups preserves
    that: the result is "what share of the average member of this group's
    variance comes from that group".
    """
    groups = list(order) if order else sorted(set(mapping.values()))
    groups = [g for g in groups if any(mapping.get(c) == g for c in conn.theta.index)]
    M = conn.theta

    agg = pd.DataFrame(0.0, index=groups, columns=groups)
    for g_to in groups:
        rows = [c for c in M.index if mapping.get(c) == g_to]
        if not rows:
            continue
        for g_from in groups:
            cols = [c for c in M.columns if mapping.get(c) == g_from]
            if cols:
                agg.loc[g_to, g_from] = M.loc[rows, cols].to_numpy().sum() / len(rows)
    agg.index.name, agg.columns.name = "to_category", "from_category"

    off = agg.to_numpy(float).copy()
    np.fill_diagonal(off, 0.0)
    from_ = pd.Series(off.sum(axis=1), index=groups, name="from")
    to = pd.Series(off.sum(axis=0), index=groups, name="to")
    return Connectedness(theta=agg, from_=from_, to=to,
                         net=(to - from_).rename("net"),
                         tci=float(from_.mean()))


# ------------------------------------------------------------- rolling analysis

def rolling_connectedness(Y: pd.DataFrame, window: int = 60, p: int = 2,
                          H: int = 12, method: str = "ols",
                          step: int = 1, verbose: bool = False, **kw):
    """
    Connectedness re estimated on a rolling window.

    Returns
    -------
    tci : Series indexed by the window's LAST date. Dating each estimate at the
          end of its window means the value at date t uses only data up to t,
          so the series can be read as it would have been seen in real time.
    net : DataFrame of net directional connectedness, same index.
    """
    dates, tcis, nets = [], [], []
    n_fail = 0
    for end in range(window, len(Y) + 1, step):
        chunk = Y.iloc[end - window:end]
        try:
            c = connectedness_from_data(chunk, p=p, H=H, method=method, **kw)
        except (RuntimeError, np.linalg.LinAlgError):
            n_fail += 1
            continue
        dates.append(chunk.index[-1])
        tcis.append(c.tci)
        nets.append(c.net)
        if verbose and len(dates) % 25 == 0:
            print(".", end="", flush=True)
    if verbose:
        print(f" {len(dates)} windows" + (f", {n_fail} skipped" if n_fail else ""))
    return (pd.Series(tcis, index=pd.Index(dates, name="date"), name="tci"),
            pd.DataFrame(nets, index=pd.Index(dates, name="date")))


# --------------------------------------------------------------- uncertainty

def bootstrap_connectedness(Y: pd.DataFrame, n_boot: int = 500, p: int = 2,
                            H: int = 12, method: str = "ols",
                            block: int = 4, seed: int = 0, verbose: bool = False,
                            mapping: Optional[dict] = None,
                            order: Optional[Sequence[str]] = None, **kw):
    """
    RESIDUAL bootstrap confidence intervals for NET and TCI.

    Not a moving block bootstrap over the rows. Reshuffling blocks of
    observations breaks the autocorrelation across every block boundary, and
    that autocorrelation is precisely what a VAR estimates, so the resampled
    series are not draws from the fitted process. The symptom is unmissable:
    done that way here, the point estimate for the strongest transmitter fell
    OUTSIDE its own confidence interval.

    The correct procedure regenerates data from the fitted model:

        1. fit the VAR once on the real data
        2. resample its residuals, in short blocks to retain any remaining
           contemporaneous and serial structure
        3. run them back through the fitted recursion to build a synthetic
           path with the same dynamics
        4. refit and recompute connectedness on that path

    With `mapping` supplied, each draw is aggregated to groups before NET is
    taken, which is the level at which these measures are precise enough to
    carry an interval: a group average pools many categories, whereas a single
    category's NET is estimated from one equation of a large system.

    Returns (net_draws DataFrame, tci_draws ndarray).
    """
    fitter = {"ols": fit_var_ols, "lasso": fit_var_lasso}[method]
    names = list(Y.columns)
    base = fitter(Y.to_numpy(float), p=p, names=names, **kw)
    if base.intercept is None:
        raise RuntimeError("fitted VAR did not retain an intercept")

    resid = base.resid
    T_eff, N = resid.shape
    T = len(Y)
    Y0 = Y.to_numpy(float)[:p]
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T_eff / block))

    draws, tcis = [], []
    for b in range(n_boot):
        starts = rng.integers(0, max(T_eff - block, 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:T_eff]
        e = resid[idx]

        path = np.empty((T, N))
        path[:p] = Y0
        for t in range(p, T):
            acc = base.intercept.copy()
            for l in range(p):
                acc = acc + base.A[l] @ path[t - l - 1]
            path[t] = acc + e[t - p]
        if not np.all(np.isfinite(path)):
            continue

        sample = pd.DataFrame(path, columns=names)
        try:
            c = connectedness_from_data(sample, p=p, H=H, method=method, **kw)
        except (RuntimeError, np.linalg.LinAlgError):
            continue
        if mapping is not None:
            c = aggregate_connectedness(c, mapping, order=order)
        draws.append(c.net)
        tcis.append(c.tci)
        if verbose and (b + 1) % 50 == 0:
            print(".", end="", flush=True)
    if verbose:
        print(f" {len(draws)}/{n_boot} draws usable")
    return pd.DataFrame(draws), np.array(tcis)
