
"""
CPI category series for the sticky-vs-flexible project (H1 + H2).

BLS CPI series IDs are built like this:

    CU  S  R  0000  SEHA
    |   |  |  |     |
    |   |  |  |     +-- item code (what's being priced)
    |   |  |  +-------- area code (0000 = U.S. city average)
    |   |  +----------- periodicity (R = monthly)
    |   +-------------- S = seasonally adjusted, U = not seasonally adjusted
    +------------------ CU = CPI for All Urban Consumers (CPI-U)

Categories are chosen to line up with Table 1 of:
    Bryan, M. F. & Meyer, B. (2010). "Are Some Prices in the CPI More Forward
    Looking Than Others? We Think So." Federal Reserve Bank of Cleveland,
    Economic Commentary 2010-02. https://doi.org/10.26509/frbc-ec-201002
That table is the basis for the Atlanta Fed's sticky-price CPI. A component is
"sticky" if its price changes less often than every 4.3 months on average
(Bils & Klenow 2004), otherwise "flexible".

Each entry: name -> (BLS item code, label from Bryan & Meyer Table 1, months between price changes)

Item codes were written from memory. ALWAYS check them against the series titles
returned by fetch_cpi_categories() before using the data.
"""

CPI_CATEGORIES = {
    # ---------------- Flexible (price changes at least every 4.3 months) ----------------
    "Cereals and bakery products":            ("SAF111", "flexible", 3.3),
    "Meats, poultry, fish, and eggs":         ("SAF112", "flexible", 1.9),
    "Dairy and related products":             ("SEFJ",   "flexible", 2.6),
    "Fruits and vegetables":                  ("SAF113", "flexible", 1.3),  # table splits fresh (1.3) / processed (3.2); both flexible
    "Nonalcoholic beverages":                 ("SAF114", "flexible", 2.7),
    "Motor fuel":                             ("SETB",   "flexible", 0.7),
    "Fuel oil and other fuels":               ("SEHE",   "flexible", 1.5),
    "Electricity":                            ("SEHF01", "flexible", 1.6),  # table row is "Gas (piped) and electricity"
    "Utility (piped) gas service":            ("SEHF02", "flexible", 1.6),  # same table row as electricity
    "Lodging away from home":                 ("SEHB",   "flexible", 3.1),
    "Men's and boys' apparel":                ("SAA1",   "flexible", 3.2),
    "Women's and girls' apparel":             ("SAA2",   "flexible", 2.3),
    "Footwear":                               ("SEAE",   "flexible", 3.4),
    "New vehicles":                           ("SETA01", "flexible", 2.0),
    "Used cars and trucks":                   ("SETA02", "flexible", 2.0),
    "Car and truck rental":                   ("SETA04", "flexible", 1.2),
    "Motor vehicle parts and equipment":      ("SETC",   "flexible", 4.1),
    "Tobacco and smoking products":           ("SEGA",   "flexible", 4.2),

    # ---------------- Sticky (price changes less often than every 4.3 months) ----------------
    "Alcoholic beverages":                    ("SAF116", "sticky", 7.3),
    "Food away from home":                    ("SEFV",   "sticky", 10.7),
    "Rent of primary residence":              ("SEHA",   "sticky", 11.0),
    "Owners' equivalent rent of residences":  ("SEHC",   "sticky", 11.0),  # table lists OER by region; all 11.0
    "Tenants' and household insurance":       ("SEHD",   "sticky", 10.1),
    "Water, sewer, and trash collection":     ("SEHG",   "sticky", 14.3),
    "Household furnishings and operations":   ("SAH3",   "sticky", 5.3),
    "Motor vehicle maintenance and repair":   ("SETD",   "sticky", 5.8),
    "Motor vehicle insurance":                ("SETE",   "sticky", 5.9),
    "Motor vehicle fees":                     ("SETF",   "sticky", 16.4),
    "Public transportation":                  ("SETG",   "sticky", 9.4),
    "Medical care commodities":               ("SAM1",   "sticky", 6.2),
    "Medical care services":                  ("SAM2",   "sticky", 14.0),
    "Recreation":                             ("SAR",    "sticky", 7.9),
    "Education":                              ("SAE1",   "sticky", 11.1),
    "Communication":                          ("SAE2",   "sticky", 8.4),
    "Personal care products":                 ("SEGB",   "sticky", 6.7),
    "Personal care services":                 ("SEGC",   "sticky", 23.7),
    "Miscellaneous personal services":        ("SEGD",   "sticky", 25.9),
}

# Aggregates: useful as benchmarks / H2 context, NOT included in clustering.
CPI_AGGREGATES = {
    "All items": "SA0",
    "Core (less food & energy)": "SA0L1E",
}


def category_items():
    """{name: item_code} for the clustering categories."""
    return {name: code for name, (code, _, _) in CPI_CATEGORIES.items()}


def category_labels():
    """{name: 'sticky' | 'flexible'} from Bryan & Meyer (2010) Table 1."""
    return {name: label for name, (_, label, _) in CPI_CATEGORIES.items()}


def category_frequency():
    """{name: average months between price changes} (Bils & Klenow via Bryan & Meyer)."""
    return {name: freq for name, (_, _, freq) in CPI_CATEGORIES.items()}


def build_series_ids(items, seasonally_adjusted=True, area="0000"):
    """{name: item_code} -> {series_id: name}."""
    sa_flag = "S" if seasonally_adjusted else "U"
    return {f"CU{sa_flag}R{area}{code}": name for name, code in items.items()}


# Monthly FRED series. Oil is used in H1 (as a feature) and H2; the rest are H2 features.
FRED_SERIES = {
    "MCOILWTICO": "oil_price",       # WTI crude oil, monthly average ($/barrel)
    "UNRATE": "unemployment_rate",   # %
    "FEDFUNDS": "fed_funds_rate",    # %
    "PPIACO": "ppi_commodities",     # Producer Price Index, all commodities
}

