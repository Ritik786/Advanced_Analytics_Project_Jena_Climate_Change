"""Build the Markdown data-quality report for the prepared hourly data."""

from __future__ import annotations

import pandas as pd

from jena_forecast import config
from jena_forecast.data import (
    IMPUTED_COLUMN,
    N_READINGS_COLUMN,
    SPLIT_COLUMN,
    PreparationResult,
    long_gaps,
    timezone_verdict,
    validate_hourly,
)

_SPLIT_ORDER = ("train", "val", "test")


def _table(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    return df.to_markdown(floatfmt=floatfmt)


def _counts(d: dict[str, int]) -> str:
    if not d:
        return "none"
    return ", ".join(f"`{k}`: {v:,}" for k, v in d.items())


def build_report(result: PreparationResult) -> str:
    """Return the data-quality report as Markdown."""
    hourly, stats, gaps = result.hourly, result.stats, result.gaps
    target = config.TARGET_COLUMN
    problems = validate_hourly(hourly)
    lines: list[str] = ["# Data-quality report: Jena Climate 2009–2016", ""]

    lines += [
        "## Summary",
        "",
        f"- Raw file: `{config.RAW_CSV_PATH.relative_to(config.PROJECT_ROOT).as_posix()}`, "
        f"{stats.raw_rows:,} rows of 10-minute readings, "
        f"{stats.raw_start} to {stats.raw_end}.",
        f"- Output: `{config.HOURLY_DATA_PATH.relative_to(config.PROJECT_ROOT).as_posix()}`, "
        f"{len(hourly):,} hourly rows, {hourly.index.min()} to {hourly.index.max()}.",
        f"- Target `{target}`: {int(hourly[IMPUTED_COLUMN].sum()):,} hours imputed "
        f"({hourly[IMPUTED_COLUMN].mean():.2%}).",
        "- Final checks: "
        + ("**all passed** (sorted, unique, regular hourly grid, no missing values, "
           "every hour in a split)." if not problems else "**FAILED**: " + "; ".join(problems)),
        "",
    ]

    lines += [
        "## Raw-data issues and how they were handled",
        "",
        "| Issue | Count | Handling |",
        "|---|---|---|",
        f"| Rows with a duplicate timestamp | {stats.duplicate_rows_dropped:,} "
        f"({stats.exact_duplicate_rows:,} exact copies) | dropped, first occurrence kept |",
        f"| Timestamps going backwards | {stats.out_of_order_steps:,} | rows sorted by time |",
        f"| Sentinel `{config.SENTINEL_VALUE:g}` values | "
        f"{sum(stats.sentinel_values.values()):,} | set to missing "
        f"({_counts(stats.sentinel_values)}) |",
        "| Implausible values after cleaning | 0 | checked: "
        + ", ".join(f"`{c}` in [{lo:g}, {hi:g}]" for c, (lo, hi) in config.PLAUSIBLE_RANGES.items())
        + "; any violation stops the pipeline |",
        f"| Missing (NaN) cells in the file | "
        f"{sum(stats.missing_before_cleaning.values()):,} | left missing until imputation |",
        f"| Gaps in the 10-minute record | {len(gaps):,} "
        f"({int(gaps['missing_readings'].sum()) if len(gaps) else 0:,} readings) "
        "| see below |",
        "",
        f"Rows after cleaning: {stats.clean_rows:,}.",
        "",
    ]

    lines += ["### Gaps in the 10-minute record", ""]
    if len(gaps):
        g = gaps.copy()
        g["duration"] = g["first_after"] - g["last_before"]
        lines += [_table(g.set_index("last_before")), ""]
    else:
        lines += ["None.", ""]

    lines += _timezone_section(result.dst)

    lines += [
        "## Hourly preparation",
        "",
        "- **Hourly value at t = aggregate of the readings in (t − 1 h, t]**. Each value is "
        "fully known at time t, so no future information leaks into a forecast made at t.",
        f"- Mean for most variables; maximum for `{config.MAX_WIND_SPEED_COLUMN}`; "
        f"`{config.WIND_DIRECTION_COLUMN}` is the direction of the mean wind vector "
        "(missing for perfectly calm hours, then imputed like other gaps).",
        f"- Continuous hourly index. Gaps of up to {config.MAX_INTERPOLATION_GAP_HOURS} h are "
        "filled by **time-based linear interpolation** (this uses the value after the gap, "
        "i.e. slightly after a forecast origin inside the gap). Longer gaps are filled with "
        f"the value **{config.SEASON_LENGTH} h earlier** (past data only), flagged and listed "
        "below.",
        f"- Extra columns: `{N_READINGS_COLUMN}` (10-minute readings of the target in the "
        f"hour), `{IMPUTED_COLUMN}` (target was imputed), `{SPLIT_COLUMN}`.",
        "",
        f"Hourly values filled per column: {_counts(result.filled_per_column)}.",
        "",
    ]

    hg = result.hourly_gaps
    short = hg[hg["hours"] <= config.MAX_INTERPOLATION_GAP_HOURS] if len(hg) else hg
    lines += [
        f"Short gaps (≤ {config.MAX_INTERPOLATION_GAP_HOURS} h) interpolated: {len(short):,} "
        f"gaps, {int(short['hours'].sum()) if len(short) else 0:,} hourly values.",
        "",
        f"### Long gaps (> {config.MAX_INTERPOLATION_GAP_HOURS} h)",
        "",
    ]
    lg = long_gaps(hg)
    lines += [lg.to_markdown(index=False), ""] if len(lg) else ["None.", ""]

    counts = hourly[N_READINGS_COLUMN].value_counts().sort_index()
    lines += [
        "### Readings per hour (target)",
        "",
        _table(counts.rename("hours").rename_axis("readings in hour").to_frame(), ".0f"),
        "",
    ]

    by_split = (
        hourly.groupby(SPLIT_COLUMN)
        .agg(
            start=(target, lambda s: s.index.min()),
            end=(target, lambda s: s.index.max()),
            hours=(target, "size"),
            imputed=(IMPUTED_COLUMN, "sum"),
            mean=(target, "mean"),
            std=(target, "std"),
            min=(target, "min"),
            max=(target, "max"),
        )
        .reindex(list(_SPLIT_ORDER))
    )
    lines += [f"## Splits (target `{target}`)", "", _table(by_split), ""]

    summary = hourly.drop(columns=[SPLIT_COLUMN, IMPUTED_COLUMN, N_READINGS_COLUMN]).describe().T
    lines += [
        "## All variables (hourly, after preparation)",
        "",
        _table(summary[["mean", "std", "min", "50%", "max"]]),
        "",
    ]
    return "\n".join(lines)


def _timezone_section(dst: pd.DataFrame) -> list[str]:
    verdict = timezone_verdict(dst)
    conclusion = {
        "fixed offset": "**the timestamps use a fixed UTC offset with no daylight-saving "
        "time.** This check cannot tell *which* fixed offset (e.g. UTC or UTC+1).",
        "local time with DST": "**the timestamps are local time with daylight-saving time** "
        "(missing hour in March, repeated hour in October).",
        "inconclusive": "**inconclusive**: the switch hours show neither a clean fixed "
        "offset nor a consistent DST pattern; see the table.",
    }[verdict]
    lines = [
        "### Timezone of the timestamps",
        "",
        f"Raw readings in the hour after {config.DST_SWITCH_HOUR:02d}:00 on every "
        f"daylight-saving switch date ({len(dst)} dates). With DST the hour is skipped in "
        "spring and repeated in autumn.",
        "",
        f"Conclusion: {conclusion}",
        "",
    ]
    if len(dst):
        lines += [dst.to_markdown(index=False), ""]
    return lines
