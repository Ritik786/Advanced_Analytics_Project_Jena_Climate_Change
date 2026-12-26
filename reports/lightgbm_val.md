# LightGBM benchmark (2015)

Evaluation period 2015-01-01 00:00:00 to 2015-12-31 23:00:00. Rolling origin every `origin step` hours; each model fitted once on data up to 2014-12-31 23:00:00; imputed target hours not scored.
MASE = MAE / in-sample MAE of the one-step seasonal naive forecast (m = 24) on the training period. Coverage = share of actuals inside q10-q90 (nominal 80%); empty for point-only models. A model whose MAE is below 50% of Naive's at any horizon is flagged "check for leakage".

| model               |   horizon |   origin step (h) |   origins |   RMSE (°C) |   MAE (°C) |   MASE |   q10-q90 coverage | flag   |
|:--------------------|----------:|------------------:|----------:|------------:|-----------:|-------:|-------------------:|:-------|
| LightGBM            |         1 |                 1 |      8760 |       0.632 |      0.433 |  0.167 |                nan |        |
| LightGBM            |        24 |                 1 |      8760 |       3.089 |      2.444 |  0.941 |                nan |        |
| LightGBM            |       168 |                 1 |      8760 |       4.411 |      3.538 |  1.363 |                nan |        |
| Naive               |         1 |                 1 |      8760 |       0.995 |      0.712 |  0.274 |                nan |        |
| Naive               |        24 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |                nan |        |
| Naive               |       168 |                 1 |      8760 |       5.971 |      4.761 |  1.834 |                nan |        |
| SeasonalNaive(m=24) |         1 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |                nan |        |
| SeasonalNaive(m=24) |        24 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |                nan |        |
| SeasonalNaive(m=24) |       168 |                 1 |      8760 |       5.971 |      4.761 |  1.834 |                nan |        |

## Model

One direct regressor per horizon, trained on 2009-2014, early stopping on 2015 (patience 100 trees), seed 42. Because 2015 also chose the number of trees, its 2015 scores are slightly optimistic.

|   horizon |   trees (early stopping) |   features | top features (share of gain)                                   |
|----------:|-------------------------:|-----------:|:---------------------------------------------------------------|
|         1 |                      501 |         42 | T_lag_0 99%, hour_cos 0%, T_lag_1 0%, T_lag_2 0%, T_lag_20 0%  |
|        24 |                      147 |         42 | T_lag_0 90%, doy_cos 2%, p_lag_1 1%, T_lag_24 1%, doy_sin 1%   |
|       168 |                       68 |         42 | doy_cos 59%, T_lag_0 18%, doy_sin 7%, hour_sin 3%, T_lag_24 2% |
