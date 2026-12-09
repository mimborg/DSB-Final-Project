
adjusted our hypothesis tests to reflect some existing assumptions with CPI data

H1: CPI categories tend to naturally split into groups of 'flexible' and 'sticky'
- Data: monthly inflation for 30–50 CPI categories from BLS, roughly 2000–present.
- ML: describe each category with features such as volatility, how often its price changes, how strongly it correlates with energy prices, and autocorrelation. Then cluster with k-means or hierarchical clustering.
- Test: the Atlanta Fed already publishes a "sticky vs. flexible" classification of CPI components. Compare your clusters to it using the adjusted Rand index, and run a permutation test (shuffle the labels many times) to show the agreement isn't chance.
- Null: cluster assignments don't match the sticky/flexible split any better than random.

H2: flexible categories are easier to forecast with outside economic data than sticky ones are
- Data: add outside variables from FRED, such as oil prices, the unemployment rate, the federal funds rate, and the dollar index.
- ML: train a random forest or gradient boosting model (XGBoost or LightGBM) to predict next month's inflation for each category. Compare it to a baseline that uses only the category's own past values.
- Test: measure how much the outside data improves forecasts for each category, then check whether that improvement differs between the two clusters from H1 (t-test or Mann-Whitney U).
- Null: outside data helps both groups equally.
