# Backtest results

Evaluation period 2015-01-01 00:00:00 to 2015-12-31 23:00:00. Rolling origin every hour; each model fitted once on data up to 2014-12-31 23:00:00; imputed target hours not scored.

| model               |   horizon |   forecasts scored |   MAE (°C) |
|:--------------------|----------:|-------------------:|-----------:|
| SeasonalNaive(m=24) |         1 |               8760 |      2.743 |
| SeasonalNaive(m=24) |        24 |               8760 |      2.743 |
| SeasonalNaive(m=24) |       168 |               8760 |      4.761 |
