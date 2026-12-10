"""
Assemble every figure and headline number from the saved analysis outputs.

Run after validate.py, run_rolling.py, run_forecast.py and run_horizons.py.
Writes figures/ and prints the results summary used in the write up.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import data
import plots
from connectedness import aggregate_connectedness, connectedness_from_data
from forecast import beats_random_peers

FIG = Path("figures")
DAT = Path("data")


def group_mapping(columns):
    m = {n: g for n, (_, g, _) in data.CATEGORIES.items()}
    m["Shelter rent"] = "Shelter"
    return {k: v for k, v in m.items() if k in columns}


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def main():
    FIG.mkdir(exist_ok=True)
    Y = pd.read_csv(DAT / "panel_main.csv", index_col=0, parse_dates=True)
    mapping = group_mapping(Y.columns)

    # ---------------------------------------------------------- H1 ----------
    section("H1  structure of the network")
    c = connectedness_from_data(Y, p=2, H=12, method="lasso")
    c_ols = connectedness_from_data(Y, p=2, H=12, method="ols")
    g = aggregate_connectedness(c, mapping, order=data.GROUP_ORDER)

    print(f"TCI  LASSO {c.tci:.3f}   OLS {c_ols.tci:.3f} "
          "(OLS inflated by overfitting a 33 variable VAR)")
    print("\ngroup level net connectedness:")
    print(g.ranked().round(3).to_string())

    rank_lasso = c.ranked().index.tolist()
    rank_ols = c_ols.ranked().index.tolist()
    from scipy.stats import spearmanr
    rho = spearmanr([rank_lasso.index(x) for x in rank_lasso],
                    [rank_ols.index(x) for x in rank_lasso]).statistic
    print(f"\ncategory ranking agreement LASSO vs OLS, Spearman {rho:.3f}")

    try:
        nf = pd.read_csv(DAT / "panel_nofactor.csv", index_col=0, parse_dates=True)
        c_nf = connectedness_from_data(data.merge_twins(nf), p=2, H=12, method="lasso")
        g_nf = aggregate_connectedness(c_nf, mapping, order=data.GROUP_ORDER)
        comp = pd.DataFrame({"main": g.net, "common factor removed": g_nf.net})
        print("\ngroup net, main vs common factor removed:")
        print(comp.round(3).to_string())
        print(f"Spearman {spearmanr(comp['main'], comp['common factor removed']).statistic:.3f}")
    except FileNotFoundError:
        pass

    plots.plot_net_ranking(c.ranked(), str(FIG / "net_ranking.png"),
                           title="Net inflation transmission by spending category")
    plots.plot_network(g, str(FIG / "network_groups.png"), top_edges=18,
                       title="How inflation moves between parts of the consumer economy")
    order = [cat for grp in data.GROUP_ORDER for cat in Y.columns
             if mapping.get(cat) == grp]
    bounds, run = [], 0
    for grp in data.GROUP_ORDER:
        k = sum(1 for cat in Y.columns if mapping.get(cat) == grp)
        if k:
            run += k
            bounds.append(run)
    plots.plot_heatmap(c.theta, str(FIG / "heatmap.png"), order=order,
                       boundaries=bounds[:-1])

    # ---------------------------------------------------------- H2 ----------
    section("H2  connectedness over time")
    try:
        tci = pd.read_csv(DAT / "rolling_tci_main.csv", index_col=0,
                          parse_dates=True).iloc[:, 0]
    except FileNotFoundError:
        print("rolling output not found, skipping H2")
        tci = None

    if tci is not None:
        print(f"{len(tci)} windows, {tci.index.min():%Y-%m} to {tci.index.max():%Y-%m}")
        print(f"range {tci.min():.3f} to {tci.max():.3f}, peak {tci.idxmax():%Y-%m}")
        eras = [("2006-2007 pre crisis", "2006", "2007"),
                ("2008-2010 financial crisis", "2008", "2010"),
                ("2011-2019 calm", "2011", "2019"),
                ("2020-2023 pandemic surge", "2020", "2023"),
                ("2024-2026 recent", "2024", "2026")]
        rows = {}
        for label, lo, hi in eras:
            seg = tci.loc[lo:hi]
            if len(seg):
                rows[label] = {"mean": seg.mean(), "max": seg.max(), "n": len(seg)}
        print(pd.DataFrame(rows).T.round(3).to_string())

        calm = tci.loc["2011":"2019"]
        surge = tci.loc["2020":"2023"]
        if len(calm) and len(surge):
            from scipy.stats import mannwhitneyu
            u = mannwhitneyu(surge, calm, alternative="greater")
            print(f"\nsurge vs calm: {surge.mean():.3f} vs {calm.mean():.3f}, "
                  f"rise {surge.mean() - calm.mean():+.3f}")
            print(f"Mann-Whitney p = {u.pvalue:.2e}  (windows overlap, so this "
                  "describes the gap rather than providing independent evidence)")
        plots.plot_rolling_tci(tci, str(FIG / "rolling_tci.png"), window=96)

    # ---------------------------------------------------------- H3 ----------
    section("H3  out of sample forecasting")
    try:
        summary = pd.read_csv(DAT / "horizon_summary.csv")
    except FileNotFoundError:
        print("horizon sweep not found, skipping H3")
        return

    print(summary.round(4).to_string(index=False))
    print("\nH3 predicted that net receivers gain MORE. Across every "
          "configuration the difference is near zero and mostly the wrong "
          "sign. H3 is rejected.")

    print("\nnetwork chosen peers versus randomly chosen peers:")
    for _, row in summary.iterrows():
        f = pd.read_csv(DAT / f"forecast_h{int(row.horizon)}_k{int(row.k)}.csv",
                        index_col=0)
        b = beats_random_peers(f)
        print(f"   h={int(row.horizon)} k={int(row.k)}: {b['wins']}/{b['n']} "
              f"({b['win_rate']:.0%})  binomial p = {b['binomial_p']:.4f}")

    best = summary.sort_values("mean_gain_vs_ar", ascending=False).iloc[0]
    f = pd.read_csv(DAT / f"forecast_h{int(best.horizon)}_k{int(best.k)}.csv",
                    index_col=0)
    plots.plot_forecast_gains(
        f, str(FIG / "forecast_gains.png"),
        title=f"Forecast gain from network chosen predictors "
              f"(horizon {int(best.horizon)} month, k={int(best.k)})")
    print(f"\nfigures written to {FIG}/")


if __name__ == "__main__":
    main()
