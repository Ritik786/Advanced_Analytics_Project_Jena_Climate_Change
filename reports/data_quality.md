# Data-quality report: Jena Climate 2009–2016

## Summary

- Raw file: `data/raw/jena_climate_2009_2016.csv`, 420,551 rows of 10-minute readings, 2009-01-01 00:10:00 to 2017-01-01 00:00:00.
- Output: `data/processed/jena_hourly.parquet`, 70,127 hourly rows, 2009-01-01 01:00:00 to 2016-12-31 23:00:00.
- Target `T (degC)`: 88 hours imputed (0.13%).
- Final checks: **all passed** (sorted, unique, regular hourly grid, no missing values, every hour in a split).

## Raw-data issues and how they were handled

| Issue | Count | Handling |
|---|---|---|
| Exact duplicate rows | 327 | dropped |
| Same timestamp, different values | 0 | first occurrence kept |
| Timestamps going backwards | 2 | rows sorted by time |
| Sentinel `-9999` values | 38 | set to missing (`wv (m/s)`: 18, `max. wv (m/s)`: 20) |
| Physically implausible values | 0 | set to missing (none) |
| Missing (NaN) cells in the file | 0 | left missing until imputation |
| Gaps in the 10-minute record | 5 (544 readings) | see below |

Rows after cleaning: 420,224.

### Gaps in the 10-minute record

| last_before         | first_after         |   missing_readings | duration        |
|:--------------------|:--------------------|-------------------:|:----------------|
| 2009-10-08 09:40:00 | 2009-10-08 10:10:00 |                  2 | 0 days 00:30:00 |
| 2013-05-16 08:50:00 | 2013-05-16 09:10:00 |                  1 | 0 days 00:20:00 |
| 2014-07-30 08:00:00 | 2014-07-30 08:20:00 |                  1 | 0 days 00:20:00 |
| 2014-09-24 17:00:00 | 2014-09-25 09:00:00 |                 95 | 0 days 16:00:00 |
| 2016-10-25 10:30:00 | 2016-10-28 12:50:00 |                445 | 3 days 02:20:00 |

### Timezone of the timestamps

Raw readings in the hour after 02:00 on every daylight-saving switch date (16 dates). With DST the hour is skipped in spring and repeated in autumn.

Conclusion: **the timestamps use a fixed UTC offset with no daylight-saving time.** This check cannot tell *which* fixed offset (e.g. UTC or UTC+1).

| date       | switch         |   readings_in_hour |   expected |   duplicate_timestamps |
|:-----------|:---------------|-------------------:|-----------:|-----------------------:|
| 2009-03-29 | spring forward |                  6 |          6 |                      0 |
| 2009-10-25 | fall back      |                  6 |          6 |                      0 |
| 2010-03-28 | spring forward |                  6 |          6 |                      0 |
| 2010-10-31 | fall back      |                  6 |          6 |                      0 |
| 2011-03-27 | spring forward |                  6 |          6 |                      0 |
| 2011-10-30 | fall back      |                  6 |          6 |                      0 |
| 2012-03-25 | spring forward |                  6 |          6 |                      0 |
| 2012-10-28 | fall back      |                  6 |          6 |                      0 |
| 2013-03-31 | spring forward |                  6 |          6 |                      0 |
| 2013-10-27 | fall back      |                  6 |          6 |                      0 |
| 2014-03-30 | spring forward |                  6 |          6 |                      0 |
| 2014-10-26 | fall back      |                  6 |          6 |                      0 |
| 2015-03-29 | spring forward |                  6 |          6 |                      0 |
| 2015-10-25 | fall back      |                  6 |          6 |                      0 |
| 2016-03-27 | spring forward |                  6 |          6 |                      0 |
| 2016-10-30 | fall back      |                  6 |          6 |                      0 |

## Hourly preparation

- **Hourly value at t = aggregate of the readings in (t − 1 h, t]**. Each value is fully known at time t, so no future information leaks into a forecast made at t.
- Mean for most variables; maximum for `max. wv (m/s)`; `wd (deg)` is the direction of the mean wind vector (missing for perfectly calm hours, then imputed like other gaps).
- Hours with no readings are filled **causally**: value from 24 h earlier (seasonal naive, season length 24), then forward-fill. No back-filling or interpolation, so nothing from a later split leaks into an earlier one.
- Extra columns: `n_readings` (10-minute readings of the target in the hour), `imputed` (target was imputed), `split`.

Hourly values filled per column: `p (mbar)`: 88, `T (degC)`: 88, `Tpot (K)`: 88, `Tdew (degC)`: 88, `rh (%)`: 88, `VPmax (mbar)`: 88, `VPact (mbar)`: 88, `VPdef (mbar)`: 88, `sh (g/kg)`: 88, `H2OC (mmol/mol)`: 88, `rho (g/m**3)`: 88, `wv (m/s)`: 91, `max. wv (m/s)`: 91, `wd (deg)`: 140.

### Readings per hour (target)

|   readings in hour |   hours |
|-------------------:|--------:|
|                  0 |      88 |
|                  1 |       1 |
|                  2 |       1 |
|                  3 |       1 |
|                  4 |       1 |
|                  5 |       2 |
|                  6 |   70033 |

### Imputed target hours

| first hour          | last hour           |   hours |
|:--------------------|:--------------------|--------:|
| 2014-09-24 18:00:00 | 2014-09-25 08:00:00 |      15 |
| 2016-10-25 12:00:00 | 2016-10-28 12:00:00 |      73 |

## Splits (target `T (degC)`)

| split   | start               | end                 |   hours |   imputed |   mean |   std |    min |   max |
|:--------|:--------------------|:--------------------|--------:|----------:|-------:|------:|-------:|------:|
| train   | 2009-01-01 01:00:00 | 2014-12-31 23:00:00 |   52583 |        15 |   9.17 |  8.53 | -22.59 | 35.52 |
| val     | 2015-01-01 00:00:00 | 2015-12-31 23:00:00 |    8760 |         0 |  10.51 |  7.79 |  -6.00 | 36.94 |
| test    | 2016-01-01 00:00:00 | 2016-12-31 23:00:00 |    8784 |        73 |   9.98 |  8.19 | -13.66 | 34.23 |

## All variables (hourly, after preparation)

|                 |    mean |   std |     min |     50% |     max |
|:----------------|--------:|------:|--------:|--------:|--------:|
| p (mbar)        |  989.22 |  8.35 |  925.05 |  989.57 | 1015.22 |
| T (degC)        |    9.44 |  8.41 |  -22.59 |    9.40 |   36.94 |
| Tpot (K)        |  283.48 |  8.49 |  251.04 |  283.44 |  310.92 |
| Tdew (degC)     |    4.96 |  6.72 |  -24.53 |    5.23 |   23.02 |
| rh (%)          |   76.05 | 16.39 |   13.77 |   79.32 |  100.00 |
| VPmax (mbar)    |   13.57 |  7.72 |    0.98 |   11.81 |   62.62 |
| VPact (mbar)    |    9.53 |  4.18 |    0.83 |    8.87 |   28.17 |
| VPdef (mbar)    |    4.03 |  4.87 |    0.00 |    2.19 |   44.85 |
| sh (g/kg)       |    6.02 |  2.65 |    0.52 |    5.60 |   18.02 |
| H2OC (mmol/mol) |    9.64 |  4.23 |    0.83 |    8.97 |   28.66 |
| rho (g/m**3)    | 1216.10 | 39.92 | 1073.05 | 1213.84 | 1392.00 |
| wv (m/s)        |    2.13 |  1.47 |    0.00 |    1.77 |   12.82 |
| max. wv (m/s)   |    4.41 |  2.61 |    0.00 |    3.80 |   23.50 |
| wd (deg)        |  176.32 | 85.51 |    0.01 |  198.43 |  359.99 |
