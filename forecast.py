"""Weekly product demand forecasting on the UCI Online Retail dataset.

Steps: load -> clean -> explore (EDA) -> features -> train -> compare with baselines.
Run:   python forecast.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "online_retail.csv.gz"
OUT = ROOT / "results"
TEST_WEEKS = 8      # final weeks, used once for the reported score
VAL_WEEKS = 8       # weeks before the test set, used to choose settings
TOP_N = 200         # products to forecast


def clean(raw):
    """Return valid product sales and a log of how many rows each step removed."""
    log = {"raw_rows": len(raw)}
    df = raw.copy()

    def keep(mask, name):
        nonlocal df
        log[name] = int((~mask).sum())
        df = df[mask]

    keep(~df.duplicated(), "removed_exact_duplicates")

    # An order cancelled the same day (same customer, product and quantity)
    # was never real demand, so remove the original sale as well.
    df["day"] = df.InvoiceDate.dt.normalize()
    cancelled = df.InvoiceNo.str.startswith("C")
    keys = ["CustomerID", "StockCode", "qty", "day"]
    sales = df[~cancelled & (df.Quantity > 0) & df.CustomerID.notna()].assign(qty=lambda d: d.Quantity)
    cancels = df[cancelled & df.CustomerID.notna()].assign(qty=lambda d: -d.Quantity)
    sales["n"] = sales.groupby(keys).cumcount()
    cancels["n"] = cancels.groupby(keys).cumcount()
    matched = sales.reset_index().merge(cancels[keys + ["n"]], on=keys + ["n"])["index"]
    keep(~df.index.isin(matched), "removed_same_day_cancelled_sales")

    keep(~df.InvoiceNo.str.startswith("C"), "removed_cancellation_rows")
    keep(df.Quantity > 0, "removed_non_positive_quantity")
    keep(df.UnitPrice > 0, "removed_non_positive_price")
    # Product codes start with five digits; POST, DOT, M etc. are fees/adjustments.
    keep(df.StockCode.str.match(r"^\d{5}"), "removed_non_product_codes")
    log["clean_rows"] = len(df)
    log["rows_missing_customer_id_kept"] = int(df.CustomerID.isna().sum())
    return df.drop(columns="day"), log


def explore(df):
    """Save EDA charts and return headline findings."""
    df = df.assign(revenue=df.Quantity * df.UnitPrice)
    weekly = df.set_index("InvoiceDate").resample("W-SUN").Quantity.sum().iloc[:-1]
    month = df.groupby(df.InvoiceDate.dt.to_period("M")).revenue.sum().iloc[:-1]
    weekday = df.groupby(df.InvoiceDate.dt.day_name()).revenue.sum().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], fill_value=0)
    products = df.groupby("StockCode").revenue.sum().sort_values(ascending=False)

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    weekly.plot(ax=ax[0, 0], title="Units sold per week", xlabel="")
    month.plot.bar(ax=ax[0, 1], title="Revenue per full month (GBP)", xlabel="")
    weekday.plot.bar(ax=ax[1, 0], title="Revenue by weekday (GBP)", xlabel="")
    share = products.cumsum().to_numpy() / products.sum()
    ax[1, 1].plot(np.arange(1, len(share) + 1) / len(share), share)
    ax[1, 1].set(title="Revenue concentration", xlabel="Share of products", ylabel="Share of revenue")
    fig.tight_layout()
    fig.savefig(OUT / "eda.png", dpi=120)
    plt.close(fig)

    return {
        "date_range": [str(df.InvoiceDate.min().date()), str(df.InvoiceDate.max().date())],
        "products": int(df.StockCode.nunique()),
        "uk_revenue_share": round(float(df.loc[df.Country == "United Kingdom", "revenue"].sum() / df.revenue.sum()), 3),
        "top_20pct_products_revenue_share": round(float(products.head(int(len(products) * .2)).sum() / products.sum()), 3),
        "peak_month": str(month.idxmax()),
        "peak_month_vs_median_month": round(float(month.max() / month.median()), 2),
        "weekdays_with_no_sales": [d for d, v in weekday.items() if v == 0],
    }


def weekly_table(df):
    week = df.InvoiceDate.dt.to_period("W-SUN").dt.start_time
    units = df.groupby([week, "StockCode"]).Quantity.sum().unstack(fill_value=0)
    units = units.reindex(pd.date_range(units.index.min(), units.index.max(), freq="W-MON"), fill_value=0)
    return units.iloc[:-1]   # last week is incomplete


def features(units):
    """One row per product and week, using only information from earlier weeks."""
    past = units.shift(1)
    frames = {f"lag_{k}": units.shift(k) for k in (1, 2, 3, 4)}
    frames.update({f"mean_{w}": past.rolling(w).mean() for w in (4, 8)})
    frames["std_8"] = past.rolling(8).std()
    frames["max_8"] = past.rolling(8).max()
    frames["all_products_lag_1"] = pd.DataFrame(
        {c: past.sum(axis=1, min_count=1) for c in units.columns}, index=units.index)
    frames["target"] = units
    long = pd.DataFrame({k: v.stack(future_stack=True) for k, v in frames.items()})
    long.index.names = ["week", "product"]
    long["week_of_year"] = long.index.get_level_values("week").isocalendar().week.to_numpy().astype(int)
    return long.dropna()


def scores(actual, predicted):
    error = np.abs(actual - predicted)
    return {"wape": round(float(error.sum() / actual.sum()), 4), "mae_units": round(float(error.mean()), 2)}


def fit_predict(train, test, params):
    cols = [c for c in train.columns if c != "target"]
    model = HistGradientBoostingRegressor(loss="absolute_error", random_state=42,
                                          early_stopping=False, **params)
    model.fit(train[cols], train.target)
    return np.clip(model.predict(test[cols]), 0, None)


def main():
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(DATA, dtype={"InvoiceNo": str, "StockCode": str}, parse_dates=["InvoiceDate"])
    df, cleaning = clean(raw)
    eda = explore(df)

    units = weekly_table(df)
    weeks = units.index
    test_start, val_start = weeks[-TEST_WEEKS], weeks[-TEST_WEEKS - VAL_WEEKS]
    # Choose products from pre-validation weeks only, so later sales do not leak in.
    history = units.loc[units.index < val_start]
    regular = history.columns[(history > 0).mean() >= 0.75]
    top = history[regular].sum().nlargest(TOP_N).index
    data = features(units[top])
    week = data.index.get_level_values("week")

    train, val = data[week < val_start], data[(week >= val_start) & (week < test_start)]
    grid = [{"learning_rate": r, "max_iter": n, "max_leaf_nodes": leaf, "min_samples_leaf": 30}
            for r, n in ((0.03, 200), (0.05, 300)) for leaf in (7, 15, 31)]
    best = min(grid, key=lambda p: scores(val.target, fit_predict(train, val, p))["wape"])

    # One-week-ahead forecasts on the untouched test weeks.
    final_train, test = data[week < test_start], data[week >= test_start]
    predictions = {
        "baseline_last_week": test.lag_1.to_numpy(),
        "baseline_4_week_average": test.mean_4.to_numpy(),
        "gradient_boosting": fit_predict(final_train, test, best),
    }
    results = {name: scores(test.target.to_numpy(), p) for name, p in predictions.items()}
    base = min(results["baseline_last_week"]["wape"], results["baseline_4_week_average"]["wape"])
    report = {
        "cleaning": cleaning,
        "eda": eda,
        "setup": {"products": len(top), "train_rows": len(final_train), "test_rows": len(test),
                  "test_weeks": TEST_WEEKS, "test_start": str(test_start.date()), "best_params": best},
        "test_results": results,
        "wape_reduction_vs_best_baseline": round((base - results["gradient_boosting"]["wape"]) / base, 4),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
