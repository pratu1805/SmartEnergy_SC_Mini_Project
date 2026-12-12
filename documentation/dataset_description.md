# C. Dataset description

| Item | Value (from `results/data_audit.json`, produced by running the code) |
|---|---|
| Source | UCI ML Repository, *Individual Household Electric Power Consumption* (one house in Sceaux, France) |
| File | `household_power_consumption.txt`, `;` separated |
| Records | 2,075,259 one-minute rows, 9 columns |
| Period | 16 Dec 2006 17:24 - 26 Nov 2010 21:02 |
| Missing values | 25,979 minute rows (1.25 %) marked `?` - all 7 measurements missing together, in 71 separate gaps |
| Duplicate rows / duplicate timestamps | 0 / 0 |
| Out-of-range values (rules below) | 0 |

## Columns
`Date` (dd/mm/yyyy), `Time` (hh:mm:ss), `Global_active_power` (kW, minute average), `Global_reactive_power` (kW), `Voltage` (V), `Global_intensity` (A), `Sub_metering_1` (Wh: kitchen - dishwasher, oven, microwave), `Sub_metering_2` (Wh: laundry - washer, dryer, fridge, light), `Sub_metering_3` (Wh: electric water heater and air-conditioner). Active energy not covered by the sub-meters = `Global_active_power*1000/60 - SM1 - SM2 - SM3`.

## Preprocessing and record counts at each stage
| Stage | Records |
|---|---|
| Raw minute rows | 2,075,259 |
| Unparseable timestamps / duplicates dropped | 0 / 0 |
| Minute rows with valid readings | 2,049,280 |
| Hours spanned | 34,589 |
| Hours dropped (fewer than 45 valid minutes of 60) | 438 |
| **Hourly records kept** | **34,151** |
| Train (before 1 Jan 2009) | 17,841 |
| Validation (2009) | 8,687 |
| Test (1 Jan 2010 onward) | 7,623 |
| Train hours excluded as "not normal" | 632 |
| **Train hours used to fit the network** | **17,209** |

1. **Missing values**: `?` becomes NaN. Missing minutes are *not imputed*; an hour is kept only if >= 45 of its 60 minutes are valid, and its features are averages of the valid minutes. Hours with long outages are dropped, so the network never trains on invented data.
2. **Invalid values**: physical limits (power 0-20 kW, voltage 180-280 V, current 0-100 A, sub-meters 0-200 Wh) set violations to NaN (none occurred in this file; the rule is tested in `tests/`).
3. **Duplicates**: checked on whole rows and on timestamps (none).
4. **Hourly aggregation**: ~2 M minute rows are dominated by switching noise; hourly values match how people think about consumption and keep the problem small (about 34 k records).
5. **Memory**: the file (133 MB) loads in a few seconds with pandas, so chunked reading was not needed.
6. **Scaling**: z-score, mean/std from the training hours only (saved in `models/preprocessing_info.json`).

The first and last hours (16 Dec 2006 17:xx and 26 Nov 2010 21:xx) are partial and fall out under the 45-minute rule.
