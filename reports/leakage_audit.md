# Leakage audit (future perturbation)

Backtest window 2015-01-01 00:00:00 to 2015-01-30 23:00:00; every value after 2015-01-16 00:00:00 shifted by +25 and the models rebuilt. Forecasts made at origins up to the cut-off are compared; a model passes if none of them changes (tolerance 1e-9).

| model                  |   n_compared |   max_change | passed   |   origin_step |
|:-----------------------|-------------:|-------------:|:---------|--------------:|
| Naive                  |         1276 |         0    | True     |             1 |
| SeasonalNaive(m=24)    |         1276 |         0    | True     |             1 |
| SES                    |         1276 |         0    | True     |             1 |
| Holt(damped)           |         1276 |         0    | True     |             1 |
| HoltWinters(m=24)      |         1276 |         0    | True     |             1 |
| LightGBM               |         1276 |         1.48 | False    |             1 |
| Chronos2(ctx=512)      |           19 |         0    | True     |            72 |
| Chronos2(ctx=2048)     |           19 |         0    | True     |            72 |
| Chronos2(ctx=8192)     |           19 |         0    | True     |            72 |
| Chronos2+cov(ctx=512)  |           19 |         0    | True     |            72 |
| Chronos2+cov(ctx=2048) |           19 |         0    | True     |            72 |
| Chronos2+cov(ctx=8192) |           19 |         0    | True     |            72 |
