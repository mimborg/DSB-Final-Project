"""
Out of sample test: does the transmission network carry real information?

Three models per category, differing only in which predictors they may use:
own history (ar), own history plus the network's chosen sources (network),
own history plus the same number of randomly chosen peers (kitchen).

The structural hypothesis is tested with the network as it stood BEFORE the
test period began, estimated on pre test data only. Classifying categories
with a full sample network and then correlating that against out of sample
gains would let the outcome inform the labels.

Writes data/forecast_<tag>.csv and prints the hypothesis tests.
"""

import sys
import time

import numpy as np
import pandas as pd

from connectedness import connectedness_from_data
from forecast import benjamini_hochberg, receivers_gain_more, run_forecast_study


def main(panel: str = "data/panel_main.csv",
         test_start: str = "2010-01-01", test_end: str = "2026-10-01",
         k: int = 3, model_kind: str = "ridge", net_method: str = "lasso",
         refit_every: int = 12, min_train: int = 96, tag: str = "main"):

    Y = pd.read_csv(panel, index_col=0, parse_dates=True)
    print(f"panel {Y.shape}  {Y.index.min():%Y-%m} -> {Y.index.max():%Y-%m}")
    print(f"test {test_start[:7]} -> {test_end[:7]}  k={k} model={model_kind} "
          f"network={net_method}")

    t0 = time.time()
    res = run_forecast_study(Y, list(Y.columns), test_start, test_end,
                             k=k, model_kind=model_kind, refit_every=refit_every,
                             min_train=min_train, net_p=2, net_method=net_method,
                             verbose=True)
    print(f"{len(res)} categories in {time.time() - t0:.0f}s")

    res["q_vs_ar"] = benjamini_hochberg(res["p_vs_ar"])
    res["q_vs_kitchen"] = benjamini_hochberg(res["p_vs_kitchen"])
    res.to_csv(f"data/forecast_{tag}.csv")

    cols = ["rmse_ar", "rmse_network", "gain_vs_ar", "gain_vs_kitchen",
            "p_vs_ar", "q_vs_ar"]
    print("\n" + res[cols].round(4).to_string())

    # ---- headline counts ------------------------------------------------
    n = len(res)
    print(f"\nbeat AR baseline            : {int((res.gain_vs_ar > 0).sum())}/{n}")
    print(f"beat random peer control    : {int((res.gain_vs_kitchen > 0).sum())}/{n}")
    print(f"significant vs AR (p<.05)   : {int((res.p_vs_ar < 0.05).sum())}/{n}")
    print(f"survive FDR control (q<.05) : {int((res.q_vs_ar < 0.05).sum())}/{n}")
    print(f"mean gain vs AR             : {res.gain_vs_ar.mean():+.4f}")
    print(f"median gain vs AR           : {res.gain_vs_ar.median():+.4f}")

    # ---- structural hypothesis, using the pre test network --------------
    train_end = Y.loc[:test_start].index[-2]
    net0 = connectedness_from_data(Y.loc[:train_end], p=2, H=12,
                                   method=net_method).net
    print(f"\nclassifying with the network as of {train_end:%Y-%m} "
          f"(pre test data only)")
    struct = receivers_gain_more(res, net0)
    for key in ("n_receivers", "n_transmitters", "mean_gain_receivers",
                "mean_gain_transmitters", "difference", "permutation_p",
                "spearman_rho", "spearman_p"):
        v = struct[key]
        print(f"   {key:24s} {v:+.4f}" if isinstance(v, float) else
              f"   {key:24s} {v}")
    if struct.get("note"):
        print(f"   note: {struct['note']}")

    pd.Series({k2: v for k2, v in struct.items()
               if not isinstance(v, np.ndarray)}).to_csv(
        f"data/structural_{tag}.csv")
    return res


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    for key in ("k", "refit_every", "min_train"):
        if key in kw:
            kw[key] = int(kw[key])
    main(**kw)
