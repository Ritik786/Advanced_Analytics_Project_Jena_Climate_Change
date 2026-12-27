# Final evaluation (2016)

Evaluation period 2016-01-01 00:00:00 to 2016-12-31 23:00:00. Rolling origin every `origin step` hours; each model fitted once on data up to 2014-12-31 23:00:00; imputed target hours not scored.
MASE = MAE / in-sample MAE of the one-step seasonal naive forecast (m = 24) on the training period. Coverage = share of actuals inside q10-q90 (nominal 80%); empty for point-only models. A model whose MAE is below 50% of Naive's at any horizon is flagged "check for leakage".

| model                  |   horizon |   origin step (h) |   origins |   RMSE (°C) |   MAE (°C) |   MASE |   q10-q90 coverage | flag   |
|:-----------------------|----------:|------------------:|----------:|------------:|-----------:|-------:|-------------------:|:-------|
| Chronos2(ctx=2048)     |         1 |                24 |       363 |       0.449 |      0.327 |  0.126 |              0.829 |        |
| Chronos2(ctx=2048)     |        24 |                24 |       363 |       2.859 |      2.195 |  0.845 |              0.766 |        |
| Chronos2(ctx=2048)     |       168 |                24 |       363 |       4.538 |      3.614 |  1.392 |              0.738 |        |
| Chronos2+cov(ctx=2048) |         1 |                24 |       363 |       0.454 |      0.339 |  0.131 |              0.821 |        |
| Chronos2+cov(ctx=2048) |        24 |                24 |       363 |       2.822 |      2.158 |  0.831 |              0.763 |        |
| Chronos2+cov(ctx=2048) |       168 |                24 |       363 |       4.566 |      3.609 |  1.390 |              0.777 |        |
| Holt(damped)           |         1 |                24 |       363 |       0.443 |      0.304 |  0.117 |              0.948 |        |
| Holt(damped)           |        24 |                24 |       363 |       4.249 |      3.398 |  1.309 |              1.000 |        |
| Holt(damped)           |       168 |                24 |       363 |       5.880 |      4.565 |  1.758 |              1.000 |        |
| HoltWinters(m=24)      |         1 |                24 |       363 |       0.623 |      0.489 |  0.189 |              0.931 |        |
| HoltWinters(m=24)      |        24 |                24 |       363 |       2.971 |      2.251 |  0.867 |              0.901 |        |
| HoltWinters(m=24)      |       168 |                24 |       363 |       5.270 |      4.179 |  1.610 |              0.983 |        |
| LightGBM               |         1 |                24 |       363 |       0.424 |      0.305 |  0.117 |            nan     |        |
| LightGBM               |        24 |                24 |       363 |       2.767 |      2.114 |  0.814 |            nan     |        |
| LightGBM               |       168 |                24 |       363 |       3.894 |      3.092 |  1.191 |            nan     |        |
| Naive                  |         1 |                24 |       363 |       0.721 |      0.547 |  0.211 |            nan     |        |
| Naive                  |        24 |                24 |       363 |       2.968 |      2.249 |  0.866 |            nan     |        |
| Naive                  |       168 |                24 |       363 |       5.229 |      4.146 |  1.597 |            nan     |        |
| SES                    |         1 |                24 |       363 |       0.721 |      0.547 |  0.211 |              0.917 |        |
| SES                    |        24 |                24 |       363 |       2.968 |      2.249 |  0.866 |              0.942 |        |
| SES                    |       168 |                24 |       363 |       5.229 |      4.146 |  1.597 |              0.997 |        |
| SeasonalNaive(m=24)    |         1 |                24 |       363 |       3.036 |      2.301 |  0.886 |            nan     |        |
| SeasonalNaive(m=24)    |        24 |                24 |       363 |       2.968 |      2.249 |  0.866 |            nan     |        |
| SeasonalNaive(m=24)    |       168 |                24 |       363 |       5.229 |      4.146 |  1.597 |            nan     |        |
