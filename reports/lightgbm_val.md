# LightGBM benchmark (2015)

Evaluation period 2015-01-01 00:00:00 to 2015-12-31 23:00:00. Rolling origin every `origin step` hours; each model fitted once on data up to 2014-12-31 23:00:00; imputed target hours not scored.
MASE = MAE / in-sample MAE of the one-step seasonal naive forecast (m = 24) on the training period. Coverage = share of actuals inside q10-q90 (nominal 80%); empty for point-only models. A model whose MAE is below 50% of Naive's at any horizon is flagged "check for leakage".

| model               |   horizon |   origin step (h) |   origins |   RMSE (°C) |   MAE (°C) |   MASE |   q10-q90 coverage | flag   |
|:--------------------|----------:|------------------:|----------:|------------:|-----------:|-------:|-------------------:|:-------|
| LightGBM            |         1 |                 1 |      8760 |       0.635 |      0.437 |  0.168 |                nan |        |
| LightGBM            |        24 |                 1 |      8760 |       3.100 |      2.455 |  0.946 |                nan |        |
| LightGBM            |       168 |                 1 |      8760 |       4.425 |      3.541 |  1.364 |                nan |        |
| Naive               |         1 |                 1 |      8760 |       0.995 |      0.712 |  0.274 |                nan |        |
| Naive               |        24 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |                nan |        |
| Naive               |       168 |                 1 |      8760 |       5.971 |      4.761 |  1.834 |                nan |        |
| SeasonalNaive(m=24) |         1 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |                nan |        |
| SeasonalNaive(m=24) |        24 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |                nan |        |
| SeasonalNaive(m=24) |       168 |                 1 |      8760 |       5.971 |      4.761 |  1.834 |                nan |        |

## Model

One direct regressor per horizon. The number of trees is chosen by early stopping on the held-out window 2014-07-01 to 2014-12-31 (patience 100 trees), then each model is refit on all of the training period with that number of trees; seed 42. 2015 is not used for fitting or for choosing the number of trees.

|   horizon |   trees (early stopping) |   features | top features (share of gain)                                   |
|----------:|-------------------------:|-----------:|:---------------------------------------------------------------|
|         1 |                      338 |         42 | T_lag_0 99%, hour_cos 0%, T_lag_1 0%, T_lag_2 0%, T_lag_20 0%  |
|        24 |                       89 |         42 | T_lag_0 92%, doy_cos 2%, p_lag_1 1%, T_lag_24 1%, doy_sin 0%   |
|       168 |                       54 |         42 | doy_cos 60%, T_lag_0 18%, doy_sin 6%, hour_sin 3%, T_lag_24 3% |
