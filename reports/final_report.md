# Final evaluation (2016 test year)

Period 2016-01-01 00:00:00 to 2016-12-31 23:00:00; forecast origins every 24 h at 00:00, the same for every model. Settings were frozen before this run (commit "chore: freeze final settings before test run"). Smoothing parameters refit on 2009-2015 (fit end 2015-12-31 23:00:00); LightGBM trained on 2009-2014 with early stopping on 2015; Chronos-2 zero-shot with the context lengths chosen on 2015 ({'univariate': 2048, 'with covariates': 2048}). MASE is scaled by the 2009-2014 seasonal naive.

## Results

| model                  |   horizon |   n_origins |   rmse |   mae |   mase |   coverage | flag   |
|:-----------------------|----------:|------------:|-------:|------:|-------:|-----------:|:-------|
| LightGBM               |         1 |         363 |  0.424 | 0.305 |  0.117 |    nan     |        |
| Holt(damped)           |         1 |         363 |  0.443 | 0.304 |  0.117 |      0.948 |        |
| Chronos2(ctx=2048)     |         1 |         363 |  0.449 | 0.327 |  0.126 |      0.829 |        |
| Chronos2+cov(ctx=2048) |         1 |         363 |  0.454 | 0.339 |  0.131 |      0.821 |        |
| RPT-1                  |         1 |         363 |  0.516 | 0.337 |  0.130 |    nan     |        |
| HoltWinters(m=24)      |         1 |         363 |  0.623 | 0.489 |  0.189 |      0.931 |        |
| Naive                  |         1 |         363 |  0.721 | 0.547 |  0.211 |    nan     |        |
| SES                    |         1 |         363 |  0.721 | 0.547 |  0.211 |      0.917 |        |
| SeasonalNaive(m=24)    |         1 |         363 |  3.036 | 2.301 |  0.886 |    nan     |        |
| LightGBM               |        24 |         363 |  2.767 | 2.114 |  0.814 |    nan     |        |
| Chronos2+cov(ctx=2048) |        24 |         363 |  2.822 | 2.158 |  0.831 |      0.763 |        |
| Chronos2(ctx=2048)     |        24 |         363 |  2.859 | 2.195 |  0.845 |      0.766 |        |
| SES                    |        24 |         363 |  2.968 | 2.249 |  0.866 |      0.942 |        |
| Naive                  |        24 |         363 |  2.968 | 2.249 |  0.866 |    nan     |        |
| SeasonalNaive(m=24)    |        24 |         363 |  2.968 | 2.249 |  0.866 |    nan     |        |
| HoltWinters(m=24)      |        24 |         363 |  2.971 | 2.251 |  0.867 |      0.901 |        |
| RPT-1                  |        24 |         363 |  3.069 | 2.332 |  0.898 |    nan     |        |
| Holt(damped)           |        24 |         363 |  4.249 | 3.398 |  1.309 |      1.000 |        |
| LightGBM               |       168 |         363 |  3.894 | 3.092 |  1.191 |    nan     |        |
| Chronos2(ctx=2048)     |       168 |         363 |  4.538 | 3.614 |  1.392 |      0.738 |        |
| Chronos2+cov(ctx=2048) |       168 |         363 |  4.566 | 3.609 |  1.390 |      0.777 |        |
| Naive                  |       168 |         363 |  5.229 | 4.146 |  1.597 |    nan     |        |
| SeasonalNaive(m=24)    |       168 |         363 |  5.229 | 4.146 |  1.597 |    nan     |        |
| SES                    |       168 |         363 |  5.229 | 4.146 |  1.597 |      0.997 |        |
| RPT-1                  |       168 |         363 |  5.230 | 4.169 |  1.606 |    nan     |        |
| HoltWinters(m=24)      |       168 |         363 |  5.270 | 4.179 |  1.610 |      0.983 |        |
| Holt(damped)           |       168 |         363 |  5.880 | 4.565 |  1.758 |      1.000 |        |

## Leakage rule (MAE below 50% of Naive at any horizon)

No model is flagged.

## Diebold-Mariano tests (squared loss, HLN correction, two-sided)

Negative statistic: the first model has the lower loss. `lags`: autocovariance lags used for overlapping forecast windows.

| model              | versus            |   horizon | loss    |   rmse_model |   rmse_versus |   n |   lags |   mean_loss_diff |   dm_stat |   p_value |
|:-------------------|:------------------|----------:|:--------|-------------:|--------------:|----:|-------:|-----------------:|----------:|----------:|
| Chronos2(ctx=2048) | HoltWinters(m=24) |        24 | squared |        2.859 |         2.971 | 363 |      0 |          -0.6533 |    -2.182 | 0.02972   |
| Chronos2(ctx=2048) | HoltWinters(m=24) |       168 | squared |        4.538 |         5.27  | 363 |      6 |          -7.179  |    -4.98  | 9.84e-07  |
| Chronos2(ctx=2048) | Naive             |        24 | squared |        2.859 |         2.968 | 363 |      0 |          -0.6333 |    -2.13  | 0.03383   |
| Chronos2(ctx=2048) | Naive             |       168 | squared |        4.538 |         5.229 | 363 |      6 |          -6.751  |    -4.888 | 1.536e-06 |

## Smoothing parameters (fitted on 2009-2015)

| model             |   alpha |        beta |      gamma |   phi | fit_end             |
|:------------------|--------:|------------:|-----------:|------:|:--------------------|
| SES               |  0.9999 | nan         | nan        | nan   | 2015-12-31 23:00:00 |
| Holt(damped)      |  0.9999 |   0.91243   | nan        |   0.8 | 2015-12-31 23:00:00 |
| HoltWinters(m=24) |  0.9067 |   9.067e-05 |   0.093294 | nan   | 2015-12-31 23:00:00 |

Figures: results_by_horizon.png, example_week.png.
