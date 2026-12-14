# Retail Demand Forecasting

Forecasts next week's unit demand for 200 regularly selling products, using one year of UK online retail transactions.

## Run it
Needs Python 3.12 or newer.

    pip install -r requirements.txt
    python forecast.py

Outputs: `results/metrics.json` and `results/eda.png`.

## Data
[Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), Daqing Chen, UCI Machine Learning Repository, licensed CC BY 4.0.
541,909 transaction rows, December 2010 to December 2011.

## Cleaning
Removed exact duplicates, sales cancelled the same day, cancellation rows, non-positive quantities and prices, and non-product codes (postage, fees, adjustments). Rows without a customer ID are kept, because they are still demand. 521,762 rows remain.

## EDA findings
- The UK accounts for 84.7% of revenue.
- The top 20% of products earn 78.2% of revenue.
- November 2011 is the peak month, at 1.99 times the median month.
- There are no Saturday sales.

![EDA](results/eda.png)

## Method
- Target: units sold per product in the next week.
- Features: previous 1 to 4 weeks, rolling mean, spread and maximum, total demand last week, week of year.
- Model: scikit-learn HistGradientBoostingRegressor with absolute-error loss.
- Split by time: settings chosen on an 8-week validation period, score reported on the following 8 weeks.
- Products are selected using only data from before the validation period.

## Results (8 test weeks, 1,600 forecasts)
| Method | WAPE | MAE (units) |
|---|---|---|
| Last week's sales | 68.7% | 147.0 |
| 4-week average | 56.5% | 120.9 |
| Gradient boosting | **53.0%** | **113.5** |

The model's WAPE is 6.2% lower than the better baseline (relative).

## Limitations
- Only one year of data, so yearly seasonality cannot be learned properly.
- The error is still high: weekly demand per product is volatile and includes bulk orders.
- No promotion, stock-out or holiday information.
