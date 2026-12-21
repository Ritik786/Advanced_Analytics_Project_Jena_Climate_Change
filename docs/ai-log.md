# AI usage log

Record every notable mistake an AI assistant made in this project, how we caught it, and how we fixed it.

| # | Date | Tool / model | Task | What went wrong | How we noticed | Fix / outcome | Logged by |
|---|------|--------------|------|-----------------|----------------|---------------|-----------|
| 1 | 2026-12-20 | Claude Code (Opus 5.5) | prepare_data pipeline | Used `pd.Timedelta("h")` to get the hourly step; pandas rejects a unit without a number, so validation and the report crashed. | 4 pytest failures (`ValueError: unit abbreviation w/o a number`). | Added `freq_to_timedelta()` (via `to_offset`) plus a test. |
| 2 | 2026-12-20 | Claude Code (Opus 5.5) | prepare_data pipeline | First draft set the `imputed` flag when *any* column was missing, so calm hours (no wind direction) would have been marked as imputed even though the temperature was measured. | Self-review before running. | Flag now means "target had no readings this hour"; other columns' fills are counted separately in the report. |
