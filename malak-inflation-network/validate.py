"""
Does the connectedness estimator actually work?

Before running any method on real CPI data we check it against data where the
true answer is known by construction. We simulate a VAR whose coefficient
matrix encodes a transmission chain we chose ourselves, then ask whether the
estimator recovers that chain. If it cannot find a network we planted, nothing
it reports about the real economy should be believed.

Four checks:

    1. ALGEBRA      independent series must decompose to the identity, and
                    every normalized row must sum to one.
    2. RECOVERY     on a planted upstream -> downstream chain, does NET rank
                    the known transmitters above the known receivers?
    3. SPARSE       with 30 series and ~300 months, does LASSO still recover
                    the ordering where OLS is overwhelmed?
    4. REGIME       if transmission strengthens halfway through the sample,
                    does the rolling TCI detect the break?
    5. FORECAST     end to end: with the network re-estimated inside each
                    training window, do network chosen predictors beat an AR
                    baseline on the nodes we planted as receivers, and not on
                    the node we planted as the source?

Run:  python validate.py
"""

import numpy as np
import pandas as pd

from connectedness import (
    connectedness_from_data, fit_var_ols, gfevd, rolling_connectedness,
)

RNG = np.random.default_rng(20261203)


def _rng(seed: int):
    """
    Each check draws from its OWN seeded generator.

    Sharing one module level generator would make every check's result depend
    on which checks ran before it, so a suite run and a single check run could
    disagree. That is the kind of irreproducibility this file exists to rule out.
    """
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ simulation

def simulate_var1(A: np.ndarray, T: int, sigma: np.ndarray = None,
                  burn: int = 500, rng=RNG) -> np.ndarray:
    """Simulate y_t = A y_{t-1} + e_t, discarding a burn in."""
    N = A.shape[0]
    sigma = np.eye(N) if sigma is None else sigma
    L = np.linalg.cholesky(sigma)
    y = np.zeros(N)
    out = np.empty((T, N))
    for t in range(-burn, T):
        y = A @ y + L @ rng.standard_normal(N)
        if t >= 0:
            out[t] = y
    return out


def economy_chain():
    """
    A six node stand in for the economy, built as a strict upstream chain:

        Energy -> Food1, Food2, Goods -> Services -> Shelter

    Energy receives nothing, so it must come out a net transmitter.
    Shelter sends nothing and is highly persistent, so it must come out a
    net receiver. Those two predictions are what check 2 tests.
    """
    names = ["Energy", "Food1", "Food2", "Goods", "Services", "Shelter"]
    A = np.zeros((6, 6))
    np.fill_diagonal(A, [0.30, 0.20, 0.20, 0.25, 0.40, 0.70])
    A[1, 0] = 0.45       # Energy -> Food1
    A[2, 0] = 0.40       # Energy -> Food2
    A[3, 0] = 0.30       # Energy -> Goods
    A[4, 1] = 0.25       # Food1 -> Services
    A[4, 3] = 0.25       # Goods -> Services
    A[5, 4] = 0.30       # Services -> Shelter
    return A, names


def sparse_economy(N: int = 30, n_hubs: int = 3, density: float = 0.08, rng=RNG):
    """
    A larger, sparse economy: a few hub transmitters feeding many downstream
    nodes, plus scattered weak links. Scaled to stay comfortably stationary.
    """
    A = np.zeros((N, N))
    np.fill_diagonal(A, rng.uniform(0.15, 0.45, N))
    hubs = list(range(n_hubs))
    for h in hubs:
        for i in range(n_hubs, N):
            if rng.random() < 0.55:
                A[i, h] = rng.uniform(0.18, 0.35)
    for i in range(n_hubs, N):
        for j in range(n_hubs, N):
            if i != j and rng.random() < density:
                A[i, j] = rng.uniform(0.03, 0.10)
    # Rescale to keep the spectral radius below 1.
    radius = np.max(np.abs(np.linalg.eigvals(A)))
    if radius >= 0.95:
        A *= 0.90 / radius
    names = [f"hub{h}" for h in hubs] + [f"node{i}" for i in range(n_hubs, N)]
    return A, names, hubs


# ---------------------------------------------------------------------- checks

def check_algebra() -> bool:
    print("\n1. ALGEBRA")
    N, T = 4, 600
    indep = simulate_var1(np.diag([0.5, 0.3, 0.2, 0.4]), T, rng=_rng(101))
    fit = fit_var_ols(indep, p=1)
    theta = gfevd(fit, H=12)

    off = theta - np.diag(np.diag(theta))
    max_off = np.abs(off).max()
    rows_ok = np.allclose(theta.sum(axis=1), 1.0, atol=1e-9)

    print(f"   independent series, largest off diagonal share : {max_off:.4f}  (want < 0.05)")
    print(f"   every normalized row sums to one               : {rows_ok}")
    ok = max_off < 0.05 and rows_ok
    print(f"   -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_recovery(T: int = 320) -> bool:
    print("\n2. RECOVERY of a planted chain")
    A, names = economy_chain()
    Y = pd.DataFrame(simulate_var1(A, T, rng=_rng(202)), columns=names)
    c = connectedness_from_data(Y, p=1, H=12, method="ols")

    r = c.ranked()
    print(r.round(3).to_string())
    print(f"   TCI = {c.tci:.3f}")

    top, bottom = r.index[0], r.index[-1]
    energy_pos = c.net["Energy"] > 0
    shelter_neg = c.net["Shelter"] < 0
    print(f"   strongest net transmitter : {top}    (want Energy)")
    print(f"   strongest net receiver    : {bottom}  (want Shelter)")

    edges = c.edges(top_n=5)
    print("   strongest edges found:")
    for _, e in edges.iterrows():
        print(f"      {e['source']:>9s} -> {e['target']:<9s} {e['weight']:.3f}")

    ok = top == "Energy" and bottom == "Shelter" and energy_pos and shelter_neg
    print(f"   -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_sparse(T: int = 300, N: int = 30) -> bool:
    print(f"\n3. SPARSE recovery, N={N} series and T={T} months")
    A, names, hubs = sparse_economy(N=N, rng=_rng(303))
    Y = pd.DataFrame(simulate_var1(A, T, rng=_rng(304)), columns=names)
    hub_names = [names[h] for h in hubs]

    print(f"   dense VAR(1) would need {N * N} coefficients from {T} observations")
    results = {}
    for method in ("ols", "lasso"):
        try:
            c = connectedness_from_data(Y, p=1, H=12, method=method)
        except RuntimeError as e:
            print(f"   {method:5s}: unusable ({e})")
            results[method] = None
            continue
        rank = c.ranked().index.tolist()
        hub_ranks = sorted(rank.index(h) for h in hub_names)
        results[method] = hub_ranks
        print(f"   {method:5s}: TCI {c.tci:.3f}, planted hubs rank {hub_ranks} out of {N}")

    lasso_ranks = results.get("lasso")
    ok = lasso_ranks is not None and max(lasso_ranks) < N // 3
    print(f"   hubs land in the top third under LASSO -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_regime(T_half: int = 180) -> bool:
    print("\n4. REGIME break detected by rolling TCI")
    A_calm, names = economy_chain()
    A_shock = A_calm.copy()
    for i, j in [(1, 0), (2, 0), (3, 0), (4, 1), (4, 3), (5, 4)]:
        A_shock[i, j] *= 1.9                      # transmission intensifies
    radius = np.max(np.abs(np.linalg.eigvals(A_shock)))
    if radius >= 0.95:
        A_shock *= 0.90 / radius

    calm = simulate_var1(A_calm, T_half, rng=_rng(404))
    shock = simulate_var1(A_shock, T_half, rng=_rng(405))
    idx = pd.date_range("1996-01-01", periods=2 * T_half, freq="MS")
    Y = pd.DataFrame(np.vstack([calm, shock]), columns=names, index=idx)
    break_date = idx[T_half]

    tci, _ = rolling_connectedness(Y, window=60, p=1, H=12, method="ols")
    before = tci[tci.index < break_date].mean()
    after = tci[tci.index > break_date + pd.DateOffset(months=60)].mean()

    print(f"   mean TCI, calm regime  : {before:.3f}")
    print(f"   mean TCI, shock regime : {after:.3f}")
    print(f"   rise                   : {after - before:+.3f}")
    ok = after > before + 0.03
    print(f"   -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_forecast(T: int = 460) -> bool:
    """
    The end to end test. Energy is the planted source and is driven by nothing,
    so peers should NOT help forecast it. Food1 and Food2 are driven hard by
    Energy, so peers SHOULD help. Anything else means the pipeline is either
    leaking or inert.
    """
    from forecast import receivers_gain_more, run_forecast_study

    print("\n5. FORECAST gains follow the planted structure")
    A, names = economy_chain()
    idx = pd.date_range("1988-01-01", periods=T, freq="MS")
    Y = pd.DataFrame(simulate_var1(A, T, rng=_rng(505)), columns=names, index=idx)

    test_start, test_end = idx[-120], idx[-1]
    res = run_forecast_study(Y, names, test_start, test_end,
                             k=2, model_kind="ridge", refit_every=12,
                             min_train=96, net_p=1, verbose=True)
    cols = ["rmse_ar", "rmse_network", "gain_vs_ar", "gain_vs_kitchen", "p_vs_ar"]
    print(res[cols].round(4).to_string())

    c = connectedness_from_data(Y, p=1, H=12, method="ols")
    struct = receivers_gain_more(res, c.net)
    print(f"   mean gain, planted receivers    : {struct['mean_gain_receivers']:+.4f}")
    print(f"   mean gain, planted transmitters : {struct['mean_gain_transmitters']:+.4f}")
    print(f"   Spearman(NET, gain)             : {struct['spearman_rho']:+.3f}")

    food_gain = res.loc[["Food1", "Food2"], "gain_vs_ar"].mean()
    energy_gain = res.loc["Energy", "gain_vs_ar"]
    print(f"   gain on Food1/Food2 (driven)    : {food_gain:+.4f}  (want clearly > 0)")
    print(f"   gain on Energy (drives nothing) : {energy_gain:+.4f}  (want near 0)")

    ok = food_gain > 0.05 and energy_gain < 0.03 and struct["spearman_rho"] < 0
    print(f"   -> {'PASS' if ok else 'FAIL'}")
    return ok


# ------------------------------------------------------------------------ main

def main():
    print("=" * 66)
    print("VALIDATING THE CONNECTEDNESS ESTIMATOR ON KNOWN NETWORKS")
    print("=" * 66)
    results = {
        "algebra": check_algebra(),
        "recovery": check_recovery(),
        "sparse": check_sparse(),
        "regime": check_regime(),
        "forecast": check_forecast(),
    }
    print("\n" + "=" * 66)
    for name, ok in results.items():
        print(f"   {name:10s} {'PASS' if ok else 'FAIL'}")
    print("=" * 66)
    print("ALL CHECKS PASSED" if all(results.values()) else "SOME CHECKS FAILED")
    return all(results.values())


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)
