# EDA summary: hourly temperature in Jena

Data: splits train only, 2009-01-01 01:00:00 to 2014-12-31 23:00:00 (52,583 hours). Validation (2015) and test (2016) are not used, so nothing here can leak into tuning or evaluation. Imputed hours are excluded from all statistics.

## Trend

|   year |   mean °C |
|-------:|----------:|
|   2009 |      8.83 |
|   2010 |      7.46 |
|   2011 |      9.3  |
|   2012 |      9.66 |
|   2013 |      9.09 |
|   2014 |     10.7  |

Linear trend of annual means: **+4.16 °C per decade** (only 6 points, so weak evidence).

## Daily seasonality

|              |   daily range °C |   warmest hour |   coldest hour |
|:-------------|-----------------:|---------------:|---------------:|
| Winter (DJF) |              3.2 |             15 |              7 |
| Spring (MAM) |              7.9 |             16 |              6 |
| Summer (JJA) |              8.6 |             16 |              5 |
| Autumn (SON) |              6.1 |             15 |              7 |

## Yearly seasonality

|         |     1 |   2 |    3 |     4 |     5 |     6 |     7 |     8 |     9 |   10 |   11 |   12 |
|:--------|------:|----:|-----:|------:|------:|------:|------:|------:|------:|-----:|-----:|-----:|
| mean °C | -0.77 |   0 | 4.47 | 10.18 | 13.01 | 16.13 | 18.97 | 17.93 | 14.12 | 9.35 | 5.14 | 1.03 |

Yearly range of monthly means: 19.7 °C (coldest month 1, warmest 7).

## Autocorrelation

|     |     1 |    24 |   168 |
|:----|------:|------:|------:|
| ACF | 0.994 | 0.921 | 0.764 |

## Covariates: correlation of x at t with T at t + h

|                 |   h=0 |   h=1 |   h=24 |   h=168 |
|:----------------|------:|------:|-------:|--------:|
| Tpot (K)        |  1    |  0.99 |   0.91 |    0.76 |
| rho (g/m**3)    | -0.97 | -0.96 |  -0.87 |   -0.72 |
| VPmax (mbar)    |  0.95 |  0.94 |   0.87 |    0.73 |
| Tdew (degC)     |  0.9  |  0.9  |   0.84 |    0.69 |
| VPact (mbar)    |  0.87 |  0.87 |   0.81 |    0.67 |
| H2OC (mmol/mol) |  0.87 |  0.87 |   0.81 |    0.67 |
| sh (g/kg)       |  0.87 |  0.87 |   0.81 |    0.67 |
| VPdef (mbar)    |  0.75 |  0.74 |   0.68 |    0.57 |
| rh (%)          | -0.55 | -0.54 |  -0.5  |   -0.45 |
| max. wv (m/s)   |  0.14 |  0.14 |   0.08 |    0.07 |
| wv (m/s)        |  0.08 |  0.08 |   0.03 |    0.02 |
| wd (deg)        |  0.06 |  0.05 |   0.05 |    0.03 |
| p (mbar)        | -0.03 | -0.03 |   0.03 |    0.07 |

## Figures

- `reports/figures/01_target_timeseries.png`
- `reports/figures/02_annual_mean_trend.png`
- `reports/figures/03_daily_profile_by_season.png`
- `reports/figures/04_monthly_distribution.png`
- `reports/figures/05_hour_month_heatmap.png`
- `reports/figures/06_autocorrelation.png`
- `reports/figures/07_correlation_matrix.png`
- `reports/figures/08_covariate_lagged_correlation.png`
- `reports/figures/09_target_distribution.png`
