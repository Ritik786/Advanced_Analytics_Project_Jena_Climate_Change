# Chronos-2 context-length tuning (2015)

Evaluation period 2015-01-01 00:00:00 to 2015-12-31 23:00:00. Rolling origin every `origin step` hours; each model fitted once on data up to 2014-12-31 23:00:00; imputed target hours not scored.
MASE = MAE / in-sample MAE of the one-step seasonal naive forecast (m = 24) on the training period. Coverage = share of actuals inside q10-q90 (nominal 80%); empty for point-only models. A model whose MAE is below 50% of Naive's at any horizon is flagged "check for leakage".

| model                  |   horizon |   origin step (h) |   origins |   RMSE (°C) |   MAE (°C) |   MASE |   q10-q90 coverage | flag   |
|:-----------------------|----------:|------------------:|----------:|------------:|-----------:|-------:|-------------------:|:-------|
| Chronos2(ctx=2048)     |         1 |               168 |        53 |       0.502 |      0.358 |  0.138 |              0.849 |        |
| Chronos2(ctx=2048)     |        24 |               168 |        52 |       2.686 |      2.226 |  0.857 |              0.788 |        |
| Chronos2(ctx=2048)     |       168 |               168 |        53 |       4.238 |      3.437 |  1.324 |              0.811 |        |
| Chronos2(ctx=512)      |         1 |               168 |        53 |       0.479 |      0.360 |  0.139 |              0.811 |        |
| Chronos2(ctx=512)      |        24 |               168 |        52 |       2.821 |      2.288 |  0.881 |              0.827 |        |
| Chronos2(ctx=512)      |       168 |               168 |        53 |       4.712 |      3.801 |  1.464 |              0.792 |        |
| Chronos2(ctx=8192)     |         1 |               168 |        53 |       0.540 |      0.414 |  0.160 |              0.717 |        |
| Chronos2(ctx=8192)     |        24 |               168 |        52 |       2.752 |      2.252 |  0.867 |              0.788 |        |
| Chronos2(ctx=8192)     |       168 |               168 |        53 |       4.326 |      3.516 |  1.354 |              0.868 |        |
| Chronos2+cov(ctx=2048) |         1 |               168 |        53 |       0.501 |      0.355 |  0.137 |              0.849 |        |
| Chronos2+cov(ctx=2048) |        24 |               168 |        52 |       2.713 |      2.271 |  0.875 |              0.731 |        |
| Chronos2+cov(ctx=2048) |       168 |               168 |        53 |       4.416 |      3.618 |  1.394 |              0.849 |        |
| Chronos2+cov(ctx=512)  |         1 |               168 |        53 |       0.430 |      0.328 |  0.126 |              0.868 |        |
| Chronos2+cov(ctx=512)  |        24 |               168 |        52 |       2.749 |      2.196 |  0.846 |              0.750 |        |
| Chronos2+cov(ctx=512)  |       168 |               168 |        53 |       4.968 |      3.880 |  1.494 |              0.755 |        |
| Chronos2+cov(ctx=8192) |         1 |               168 |        53 |       0.530 |      0.408 |  0.157 |              0.717 |        |
| Chronos2+cov(ctx=8192) |        24 |               168 |        52 |       2.793 |      2.307 |  0.889 |              0.769 |        |
| Chronos2+cov(ctx=8192) |       168 |               168 |        53 |       4.374 |      3.614 |  1.392 |              0.849 |        |
| Naive                  |         1 |               168 |        53 |       0.865 |      0.606 |  0.233 |            nan     |        |
| Naive                  |        24 |               168 |        52 |       2.907 |      2.311 |  0.890 |            nan     |        |
| Naive                  |       168 |               168 |        53 |       5.280 |      4.274 |  1.646 |            nan     |        |
| SeasonalNaive(m=24)    |         1 |               168 |        53 |       3.411 |      2.639 |  1.016 |            nan     |        |
| SeasonalNaive(m=24)    |        24 |               168 |        52 |       2.907 |      2.311 |  0.890 |            nan     |        |
| SeasonalNaive(m=24)    |       168 |               168 |        53 |       5.280 |      4.274 |  1.646 |            nan     |        |

## Selected context length (lowest 24-hour RMSE, 2015 only)

| variant         | model                  |   context_length |   rmse |   mae |
|:----------------|:-----------------------|-----------------:|-------:|------:|
| univariate      | Chronos2(ctx=2048)     |             2048 |  2.686 | 2.226 |
| with covariates | Chronos2+cov(ctx=2048) |             2048 |  2.713 | 2.271 |

Overall best: **Chronos2(ctx=2048)**.
