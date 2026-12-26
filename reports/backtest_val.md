# Backtest results

Evaluation period 2015-01-01 00:00:00 to 2015-12-31 23:00:00. Rolling origin every `origin step` hours; each model fitted once on data up to 2014-12-31 23:00:00; imputed target hours not scored.
MASE = MAE / in-sample MAE of the one-step seasonal naive forecast (m = 24) on the training period. Coverage = share of actuals inside q10-q90 (nominal 80%); empty for point-only models. A model whose MAE is below 50% of Naive's at any horizon is flagged "check for leakage".

| model               |   horizon |   origin step (h) |   origins |   RMSE (°C) |   MAE (°C) |   MASE |   q10-q90 coverage | flag   |
|:--------------------|----------:|------------------:|----------:|------------:|-----------:|-------:|-------------------:|:-------|
| Holt(damped)        |         1 |                 1 |      8760 |       0.710 |      0.467 |  0.180 |              0.855 |        |
| Holt(damped)        |        24 |                 1 |      8760 |       5.235 |      3.938 |  1.517 |              0.995 |        |
| Holt(damped)        |       168 |                 1 |      8760 |       7.216 |      5.677 |  2.187 |              1.000 |        |
| HoltWinters(m=24)   |         1 |                 1 |      8760 |       0.885 |      0.663 |  0.255 |              0.822 |        |
| HoltWinters(m=24)   |        24 |                 1 |      8760 |       3.569 |      2.746 |  1.058 |              0.840 |        |
| HoltWinters(m=24)   |       168 |                 1 |      8760 |       6.023 |      4.806 |  1.851 |              0.969 |        |
| Naive               |         1 |                 1 |      8760 |       0.995 |      0.712 |  0.274 |            nan     |        |
| Naive               |        24 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |            nan     |        |
| Naive               |       168 |                 1 |      8760 |       5.971 |      4.761 |  1.834 |            nan     |        |
| SES                 |         1 |                 1 |      8760 |       0.995 |      0.713 |  0.274 |              0.828 |        |
| SES                 |        24 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |              0.905 |        |
| SES                 |       168 |                 1 |      8760 |       5.971 |      4.761 |  1.834 |              0.995 |        |
| SeasonalNaive(m=24) |         1 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |            nan     |        |
| SeasonalNaive(m=24) |        24 |                 1 |      8760 |       3.564 |      2.743 |  1.057 |            nan     |        |
| SeasonalNaive(m=24) |       168 |                 1 |      8760 |       5.971 |      4.761 |  1.834 |            nan     |        |
