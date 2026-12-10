"""
Rolling connectedness: how the transmission network changed over time.

Each estimate uses only the preceding `window` months and is dated at the last
month of its window, so the series reads as it would have been seen in real
time rather than with hindsight.

Writes data/rolling_tci_<tag>.csv and data/rolling_net_<tag>.csv.
"""

import sys
import time

import pandas as pd

from connectedness import rolling_connectedness


def main(panel: str = "data/panel_main.csv", window: int = 96,
         p: int = 2, H: int = 12, method: str = "lasso",
         step: int = 1, tag: str = "main"):
    Y = pd.read_csv(panel, index_col=0, parse_dates=True)
    print(f"panel {Y.shape}  {Y.index.min():%Y-%m} -> {Y.index.max():%Y-%m}")
    print(f"window={window} p={p} H={H} method={method} step={step}")

    t0 = time.time()
    tci, net = rolling_connectedness(Y, window=window, p=p, H=H,
                                     method=method, step=step, verbose=True)
    print(f"{len(tci)} windows in {time.time() - t0:.0f}s")

    tci.to_csv(f"data/rolling_tci_{tag}.csv")
    net.to_csv(f"data/rolling_net_{tag}.csv")

    print(f"\nTCI range {tci.min():.3f} to {tci.max():.3f}")
    print(f"peak at {tci.idxmax():%Y-%m}, trough at {tci.idxmin():%Y-%m}")
    print("\nTCI by era:")
    for label, lo, hi in [("pre-crisis 2006-2007", "2006", "2007"),
                          ("financial crisis 2008-2010", "2008", "2010"),
                          ("calm 2011-2019", "2011", "2019"),
                          ("covid shock 2020-2023", "2020", "2023"),
                          ("recent 2024-2026", "2024", "2026")]:
        seg = tci.loc[lo:hi]
        if len(seg):
            print(f"   {label:28s} mean {seg.mean():.3f}  n={len(seg)}")


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    for k in ("window", "p", "H", "step"):
        if k in kw:
            kw[k] = int(kw[k])
    main(**kw)
