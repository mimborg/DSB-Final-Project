"""
CPI category data for the inflation transmission network.

Everything is pulled from FRED's public CSV endpoint, which needs no API key.
That matters for a team project: anyone can re-run this without registering
for anything, and the pull is reproducible from a clean machine.

FRED mirrors the BLS CPI series under their original BLS identifiers:

    CU  S  R  0000  SEHA
    |   |  |  |     |
    |   |  |  |     +-- item code (what is being priced)
    |   |  |  +-------- area code (0000 = U.S. city average)
    |   |  +----------- periodicity (R = monthly)
    |   +-------------- S = seasonally adjusted, U = not seasonally adjusted
    +------------------ CU = CPI for All Urban Consumers (CPI-U)

Category choice
---------------
The 34 categories below sit at the BLS "expenditure class" level and are
mutually exclusive. That exclusivity is essential here and is the main reason
not to simply grab the headline aggregates: if one series contained another,
the two would share variance by construction and the network would report
transmission that is really just arithmetic.

Three series (tenants' insurance, personal care products, personal care
services) are published only without seasonal adjustment; they are flagged
sa=False and are deseasonalized here instead. Three further categories that a
wider study would include (motor vehicle insurance, motor vehicle fees, car
and truck rental) are not carried by FRED and are omitted; they are narrow
transport items and their absence does not affect the structure of the network.
"""

from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
CACHE = Path(__file__).parent / "data"

# name -> (FRED/BLS series id, economic group, seasonally adjusted)
CATEGORIES: dict[str, tuple[str, str, bool]] = {
    # ---- Food at home -----------------------------------------------------
    "Cereals and bakery products":           ("CUSR0000SAF111", "Food", True),
    "Meats, poultry, fish, and eggs":        ("CUSR0000SAF112", "Food", True),
    "Dairy and related products":            ("CUSR0000SEFJ",   "Food", True),
    "Fruits and vegetables":                 ("CUSR0000SAF113", "Food", True),
    "Nonalcoholic beverages":                ("CUSR0000SAF114", "Food", True),
    "Alcoholic beverages":                   ("CUSR0000SAF116", "Food", True),
    "Food away from home":                   ("CUSR0000SEFV",   "Food services", True),

    # ---- Energy -----------------------------------------------------------
    "Motor fuel":                            ("CUSR0000SETB",   "Energy", True),
    "Fuel oil and other fuels":              ("CUSR0000SEHE",   "Energy", True),
    "Electricity":                           ("CUSR0000SEHF01", "Energy", True),
    "Utility (piped) gas service":           ("CUSR0000SEHF02", "Energy", True),

    # ---- Shelter and household -------------------------------------------
    "Rent of primary residence":             ("CUSR0000SEHA",   "Shelter", True),
    "Owners' equivalent rent":               ("CUSR0000SEHC",   "Shelter", True),
    "Lodging away from home":                ("CUSR0000SEHB",   "Shelter", True),
    "Tenants' and household insurance":      ("CUUR0000SEHD",   "Shelter", False),
    "Household furnishings and operations":  ("CUSR0000SAH3",   "Household", True),
    "Water, sewer, and trash collection":    ("CUSR0000SEHG",   "Household", True),

    # ---- Apparel ----------------------------------------------------------
    "Men's and boys' apparel":               ("CUSR0000SAA1",   "Apparel", True),
    "Women's and girls' apparel":            ("CUSR0000SAA2",   "Apparel", True),
    "Footwear":                              ("CUSR0000SEAE",   "Apparel", True),

    # ---- Transportation ---------------------------------------------------
    "New vehicles":                          ("CUSR0000SETA01", "Transport", True),
    "Used cars and trucks":                  ("CUSR0000SETA02", "Transport", True),
    "Motor vehicle parts and equipment":     ("CUSR0000SETC",   "Transport", True),
    "Motor vehicle maintenance and repair":  ("CUSR0000SETD",   "Transport", True),
    "Public transportation":                 ("CUSR0000SETG",   "Transport", True),

    # ---- Medical ----------------------------------------------------------
    "Medical care commodities":              ("CUSR0000SAM1",   "Medical", True),
    "Medical care services":                 ("CUSR0000SAM2",   "Medical", True),

    # ---- Other services ---------------------------------------------------
    "Recreation":                            ("CPIRECSL",       "Other services", True),
    "Education":                             ("CUSR0000SAE1",   "Other services", True),
    "Communication":                         ("CUSR0000SAE2",   "Other services", True),
    "Personal care services":                ("CUUR0000SEGC",   "Other services", False),
    "Miscellaneous personal services":       ("CUSR0000SEGD",   "Other services", True),

    # ---- Other goods ------------------------------------------------------
    "Tobacco and smoking products":          ("CUSR0000SEGA",   "Other goods", True),
    "Personal care products":                ("CUUR0000SEGB",   "Other goods", False),
}

# Context series. Not part of the network; used for overlays and as controls.
MACRO = {
    "CPIAUCSL":   "cpi_all_items",
    "CPILFESL":   "cpi_core",
    "MCOILWTICO": "oil_price",
    "PPIACO":     "ppi_commodities",
    "UNRATE":     "unemployment_rate",
    "FEDFUNDS":   "fed_funds_rate",
}

GROUP_ORDER = ["Energy", "Food", "Food services", "Apparel", "Transport",
               "Household", "Shelter", "Medical", "Other goods", "Other services"]


# ------------------------------------------------------------------- fetching

def fetch_series(series_id: str, cache: bool = True, retries: int = 3) -> pd.Series:
    """Download one FRED series as a monthly Series, caching the raw CSV."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{series_id}.csv"

    if cache and path.exists():
        text = path.read_text()
    else:
        last = None
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(FRED_CSV.format(sid=series_id), timeout=45) as r:
                    text = r.read().decode()
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                last = exc
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"could not fetch {series_id}: {last}")
        if cache:
            path.write_text(text)

    df = pd.read_csv(io.StringIO(text))
    date_col = df.columns[0]                     # "observation_date" or "DATE"
    value_col = df.columns[1]
    s = pd.Series(
        pd.to_numeric(df[value_col], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(df[date_col]), name="date"),
        name=series_id,
    )
    return s[~s.index.duplicated()].sort_index()


def load_cpi(start: str = "1998-01-01", end: str | None = None,
             cache: bool = True, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load every category as index levels.

    Returns
    -------
    levels : DataFrame, one column per category, monthly
    info   : DataFrame with series_id, group, sa, first and last observation
    """
    cols, rows = {}, []
    for name, (sid, group, sa) in CATEGORIES.items():
        s = fetch_series(sid, cache=cache)
        cols[name] = s
        rows.append({"category": name, "series_id": sid, "group": group,
                     "seasonally_adjusted": sa,
                     "first": s.index.min().date(), "last": s.index.max().date(),
                     "n": int(s.notna().sum())})
        if verbose:
            print(".", end="", flush=True)
    if verbose:
        print()

    levels = pd.DataFrame(cols).sort_index().loc[start:end]
    info = pd.DataFrame(rows).set_index("category")
    return levels, info


def load_macro(start: str = "1998-01-01", end: str | None = None,
               cache: bool = True) -> pd.DataFrame:
    """Context series on the same monthly index."""
    cols = {}
    for sid, name in MACRO.items():
        s = fetch_series(sid, cache=cache)
        cols[name] = s.resample("MS").mean()
    return pd.DataFrame(cols).sort_index().loc[start:end]


# ------------------------------------------------------------- transformations

def to_inflation(levels: pd.DataFrame) -> pd.DataFrame:
    """
    Index levels -> monthly inflation, as 100 x the log difference.

    Log differences rather than simple percent changes: they are symmetric
    (a rise then an equal fall returns to zero) and additive across months,
    which is what a VAR on monthly rates assumes.
    """
    return np.log(levels).diff() * 100


def deseasonalize(changes: pd.DataFrame, columns=None) -> pd.DataFrame:
    """
    Remove a fixed calendar month effect from series published unadjusted.

    Without this, a category whose price always jumps in January would look
    volatile and would appear to move in lockstep with every other seasonal
    series, which the network would wrongly read as transmission.
    """
    cols = list(columns) if columns is not None else [
        n for n, (_, _, sa) in CATEGORIES.items() if not sa and n in changes.columns
    ]
    out = changes.copy()
    for col in cols:
        s = out[col]
        out[col] = s - s.groupby(s.index.month).transform("mean") + s.mean()
    return out


# Series that measure the SAME underlying price for different populations.
# BLS builds owners' equivalent rent from the same housing rent sample it uses
# for tenant rent, so the two are one price measured twice. Left separate they
# produce the single strongest edge in the network, which is a measurement
# artifact rather than transmission, and it is large enough to flip owners'
# equivalent rent from a net receiver (which economics expects) to an apparent
# net transmitter. Weights are approximate CPI relative importances.
TWIN_GROUPS: dict[str, dict[str, float]] = {
    "Shelter rent": {"Owners' equivalent rent": 0.78,
                     "Rent of primary residence": 0.22},
}


def merge_twins(changes: pd.DataFrame,
                groups: dict[str, dict[str, float]] | None = None) -> pd.DataFrame:
    """
    Collapse duplicate measurements of one price into a single weighted series.

    Note the deliberate asymmetry with motor fuel and fuel oil, which are NOT
    merged. Those are genuinely different products sold to different buyers
    that happen to share crude oil as an input. Their co-movement is a real
    economic fact about a shared cost, so it belongs in the data; it is
    discussed as a common input effect rather than silently removed.
    """
    groups = TWIN_GROUPS if groups is None else groups
    out = changes.copy()
    for new_name, members in groups.items():
        present = {c: w for c, w in members.items() if c in out.columns}
        if len(present) < 2:
            continue
        total = sum(present.values())
        combined = sum(out[c] * (w / total) for c, w in present.items())
        out = out.drop(columns=list(present))
        out[new_name] = combined
    return out


def remove_common_factor(changes: pd.DataFrame, n_factors: int = 1
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strip the shared inflation factor and return the idiosyncratic residuals.

    Every CPI category is partly driven by economy wide forces: monetary
    policy, the exchange rate, aggregate demand. If those are left in, two
    categories that merely respond to the same aggregate shock will look
    connected to each other, and the network will overstate how much inflation
    genuinely passes from one category to another.

    Projecting out the leading principal components leaves the part of each
    category's inflation that is specific to it, so the resulting network
    measures transmission rather than shared exposure.

    Returns (residuals, factors).
    """
    X = changes.to_numpy(float)
    X = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    F = U[:, :n_factors] * S[:n_factors]                 # (T, n_factors)
    loadings = Vt[:n_factors]                            # (n_factors, N)
    resid = X - F @ loadings
    factors = pd.DataFrame(
        F, index=changes.index,
        columns=[f"factor{i + 1}" for i in range(n_factors)])
    return pd.DataFrame(resid, index=changes.index, columns=changes.columns), factors


def local_demean(changes: pd.DataFrame, window: int = 36,
                 min_periods: int = 24) -> pd.DataFrame:
    """
    Express each category's inflation as a gap from its own recent norm.

    Why this exists: several persistent service categories (owners' equivalent
    rent, education, recreation, food away from home) fail an ADF test on the
    raw monthly rate. The cause is not a true unit root but a level shift,
    their inflation stepped up in 2021 and has not come back. A VAR fitted to
    series with shifting means can read that shared drift as transmission.

    Subtracting a trailing mean removes the slow component and leaves the
    high frequency co-movement that transmission actually refers to: the
    question becomes "when this category runs hot relative to its own recent
    norm, does that spill over?".

    The trailing window is shifted by one month, so the trend subtracted at
    month t uses only information available before t. That keeps the transform
    safe to use inside the forecasting exercise, where a centered trend would
    leak the future.
    """
    trend = changes.shift(1).rolling(window, min_periods=min_periods).mean()
    return (changes - trend).dropna(how="all")


def winsorize(changes: pd.DataFrame, z: float = 6.0) -> pd.DataFrame:
    """
    Clip changes beyond z robust standard deviations from the median.

    A VAR fit by least squares is highly sensitive to a handful of extreme
    months: April 2020 motor fuel alone can dominate a whole equation. Scaling
    is done with the median absolute deviation so the threshold is not itself
    set by the outliers. Clipping rather than dropping keeps the monthly index
    intact, which the lag structure depends on.
    """
    out = changes.copy()
    for col in out.columns:
        s = out[col]
        med = s.median()
        mad = (s - med).abs().median()
        if mad == 0 or not np.isfinite(mad):
            continue
        scale = 1.4826 * mad                   # MAD -> standard deviation
        out[col] = s.clip(med - z * scale, med + z * scale)
    return out


def prepare(start: str = "1998-01-01", end: str | None = None,
            winsor_z: float | None = 6.0, cache: bool = True,
            verbose: bool = True):
    """
    The standard pipeline: load, convert to inflation, deseasonalize the
    unadjusted series, optionally winsorize, drop incomplete months.

    Returns (inflation DataFrame, levels DataFrame, info DataFrame).
    """
    levels, info = load_cpi(start=start, end=end, cache=cache, verbose=verbose)
    changes = deseasonalize(to_inflation(levels))
    if winsor_z is not None:
        changes = winsorize(changes, z=winsor_z)
    changes = changes.dropna(how="any")
    return changes, levels, info


# ------------------------------------------------------------------ diagnostics

def stationarity_report(changes: pd.DataFrame) -> pd.DataFrame:
    """
    ADF and KPSS for every category.

    A VAR assumes stationary inputs. The two tests have opposite null
    hypotheses, so reporting both is more informative than either alone:
    ADF p < 0.05 rejects a unit root, KPSS p > 0.05 fails to reject
    stationarity. Agreement between them is the reassuring case.
    """
    from statsmodels.tsa.stattools import adfuller, kpss
    import warnings

    rows = {}
    for col in changes.columns:
        s = changes[col].dropna()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_p = adfuller(s, autolag="AIC")[1]
            kpss_p = kpss(s, regression="c", nlags="auto")[1]
        rows[col] = {
            "adf_p": adf_p,
            "kpss_p": kpss_p,
            "stationary": bool(adf_p < 0.05 and kpss_p > 0.05),
        }
    return pd.DataFrame(rows).T.sort_values("adf_p")
