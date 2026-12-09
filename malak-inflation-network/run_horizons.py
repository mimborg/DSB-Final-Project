"""
Post hoc extension: does the network help at longer forecast horizons?

Declared honestly as post hoc. The pre-specified H3 test was one month ahead
and it failed. The motivation for looking further is theoretical rather than
exploratory: the whole premise of a transmission network is that inflation
moves between categories WITH A DELAY, so a one month horizon is arguably the
one place the hypothesis should not be expected to show up. Every horizon run
is reported, including the ones that fail.

The network is estimated once per refit window and reused across every
configuration, because it depends on neither the horizon nor the number of
peers.
"""

import itertools

import pandas as pd

from connectedness import connectedness_from_data
from forecast import (benjamini_hochberg, precompute_networks,
                      receivers_gain_more, run_forecast_study)

PANEL = "data/panel_main.csv"
TEST_START, TEST_END = "2010-01-01", "2026-10-01"


def main():
    Y = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    print(f"panel {Y.shape}  test {TEST_START[:7]} -> {TEST_END[:7]}")

    nets = precompute_networks(Y, TEST_START, TEST_END, refit_every=12,
                               min_train=96, net_p=2, net_method="lasso")

    train_end = Y.loc[:TEST_START].index[-2]
    net0 = connectedness_from_data(Y.loc[:train_end], p=2, H=12,
                                   method="lasso").net
    print(f"classifying with the network as of {train_end:%Y-%m}\n")

    rows = []
    for horizon, k in itertools.product((1, 3, 6), (1, 3)):
        res = run_forecast_study(
            Y, list(Y.columns), TEST_START, TEST_END, k=k, horizon=horizon,
            model_kind="ridge", refit_every=12, min_train=96,
            networks=nets, share_networks=False, verbose=False)
        res["q_vs_ar"] = benjamini_hochberg(res["p_vs_ar"])
        res.to_csv(f"data/forecast_h{horizon}_k{k}.csv")

        struct = receivers_gain_more(res, net0)
        rows.append({
            "horizon": horizon, "k": k,
            "mean_gain_vs_ar": res.gain_vs_ar.mean(),
            "median_gain": res.gain_vs_ar.median(),
            "beat_ar": int((res.gain_vs_ar > 0).sum()),
            "beat_random_peers": int((res.gain_vs_kitchen > 0).sum()),
            "sig_raw": int((res.p_vs_ar < 0.05).sum()),
            "sig_fdr": int((res.q_vs_ar < 0.05).sum()),
            "n": len(res),
            "gain_receivers": struct["mean_gain_receivers"],
            "gain_transmitters": struct["mean_gain_transmitters"],
            "H3_difference": struct["difference"],
            "H3_perm_p": struct["permutation_p"],
            "spearman_rho": struct["spearman_rho"],
        })
        r = rows[-1]
        print(f"h={horizon} k={k}: mean gain {r['mean_gain_vs_ar']:+.4f}  "
              f"beat AR {r['beat_ar']}/{r['n']}  beat random {r['beat_random_peers']}/{r['n']}  "
              f"FDR sig {r['sig_fdr']}  |  H3 diff {r['H3_difference']:+.4f} "
              f"(p={r['H3_perm_p']:.3f})")

    summary = pd.DataFrame(rows)
    summary.to_csv("data/horizon_summary.csv", index=False)
    print("\n" + summary.round(4).to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
