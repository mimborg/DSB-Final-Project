
import json

import pandas as pd
import requests

BLS_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"

# Limits for registered (v2) API keys
MAX_SERIES_PER_REQUEST = 50
MAX_YEARS_PER_REQUEST = 20


def bls_api(payload):
    '''
    This function is for making the API call to public BLS data.
    Raises an error if the request fails, and prints any BLS warning messages
    (e.g. "Series does not exist", daily limit reached).
    '''
    headers = {'Content-type': 'application/json'}
    data = json.dumps(payload)
    p = requests.post(BLS_URL, data=data, headers=headers, timeout=60)
    p.raise_for_status()
    json_data = p.json()

    if json_data.get("status") != "REQUEST_SUCCEEDED":
        raise RuntimeError(f"BLS request failed: {json_data.get('message')}")
    for msg in json_data.get("message", []):
        print("BLS message:", msg)

    return json_data


def _chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _year_windows(start_year, end_year, span=MAX_YEARS_PER_REQUEST):
    y = start_year
    while y <= end_year:
        yield y, min(y + span - 1, end_year)
        y += span


def parse_bls_response(json_data):
    '''
    Turn a BLS API response into a tidy DataFrame with columns:
    series_id, date, value, plus a {series_id: title} dict (empty if catalog wasn't requested).

    - Keeps monthly periods M01-M12 only (M13 is the annual average).
    - Missing observations come back as "-" from BLS (e.g. the October 2025
      shutdown gap); these become NaN rather than being silently dropped.
    '''
    rows, titles = [], {}
    for series in json_data["Results"]["series"]:
        sid = series["seriesID"]
        if "catalog" in series:
            titles[sid] = series["catalog"].get("series_title")
        for item in series["data"]:
            period = item["period"]
            if not (period.startswith("M") and period != "M13"):
                continue
            rows.append({
                "series_id": sid,
                "date": pd.Timestamp(year=int(item["year"]), month=int(period[1:]), day=1),
                "value": pd.to_numeric(item["value"], errors="coerce"),
            })
    return pd.DataFrame(rows, columns=["series_id", "date", "value"]), titles


def fetch_bls_series(series_ids, start_year, end_year, api_key, catalog=True):
    '''
    Pull any number of series over any year range, splitting into multiple
    requests to respect the BLS limits (50 series / 20 years per request).

    Returns:
        df     -- tidy DataFrame (series_id, date, value), sorted
        titles -- {series_id: BLS series title}; use this to check the IDs are what you expect
    '''
    series_ids = list(series_ids)
    frames, titles = [], {}

    for ids in _chunks(series_ids, MAX_SERIES_PER_REQUEST):
        for y0, y1 in _year_windows(int(start_year), int(end_year)):
            payload = {
                "seriesid": ids,
                "startyear": str(y0),
                "endyear": str(y1),
                "registrationkey": api_key,
                "catalog": catalog,
            }
            df_part, titles_part = parse_bls_response(bls_api(payload))
            frames.append(df_part)
            titles.update(titles_part)

    df = (pd.concat(frames, ignore_index=True)
            .drop_duplicates(["series_id", "date"])
            .sort_values(["series_id", "date"])
            .reset_index(drop=True))

    missing = set(series_ids) - set(df["series_id"].unique())
    if missing:
        print(f"WARNING: no data returned for {sorted(missing)}")

    return df, titles


def fetch_cpi_categories(items, start_year, end_year, api_key):
    '''
    Pull CPI categories, preferring the seasonally adjusted (SA) version of each.
    If BLS has no SA series for an item, fall back to the not-seasonally-adjusted
    (NSA) one and report it.

    items: {category name: item code}, e.g. cpi_series.category_items()

    Returns:
        wide    -- DataFrame, one column per category, indexed by month
        info    -- DataFrame: name, series_id, adjusted (True/False), bls_title
                   -> CHECK bls_title matches the name you expected
    '''
    sa_ids = {f"CUSR0000{code}": name for name, code in items.items()}
    df, titles = fetch_bls_series(sa_ids, start_year, end_year, api_key)
    got = set(df["series_id"].unique())

    missing = {name: code for name, code in items.items() if f"CUSR0000{code}" not in got}
    used = {sid: name for sid, name in sa_ids.items() if sid in got}

    if missing:
        print(f"No seasonally adjusted series for {list(missing)}; trying NSA versions.")
        nsa_ids = {f"CUUR0000{code}": name for name, code in missing.items()}
        df_nsa, titles_nsa = fetch_bls_series(nsa_ids, start_year, end_year, api_key)
        df = pd.concat([df, df_nsa], ignore_index=True)
        titles.update(titles_nsa)
        used.update({sid: name for sid, name in nsa_ids.items()
                     if sid in set(df_nsa["series_id"].unique())})

    info = pd.DataFrame([
        {"name": name, "series_id": sid, "adjusted": sid.startswith("CUS"),
         "bls_title": titles.get(sid)}
        for sid, name in used.items()
    ])
    still_missing = set(items) - set(used.values())
    if still_missing:
        print(f"WARNING: nothing returned at all for {sorted(still_missing)} -- check those item codes.")

    return to_wide(df, names=used), info


def fetch_fred_series(series, start_date, api_key):
    '''
    Pull FRED series into one monthly DataFrame.

    series: {fred_id: column_name}, e.g. cpi_series.FRED_SERIES
    Requires:  pip install fredapi
    '''
    from fredapi import Fred

    fred = Fred(api_key=api_key)
    cols = {}
    for fred_id, col in series.items():
        s = fred.get_series(fred_id, observation_start=start_date)
        # force month-start dates so it lines up with the BLS data
        cols[col] = s.resample("MS").mean()
    return pd.DataFrame(cols).sort_index()


def to_wide(df, names=None):
    '''
    Pivot tidy BLS data to one column per series (index = month).
    Optionally rename columns with a {series_id: name} dict.
    '''
    wide = df.pivot(index="date", columns="series_id", values="value").sort_index()
    if names:
        wide = wide.rename(columns=names)
    return wide

