"""
preprocessing.py
================
All data preparation for SmartEnergy. The SAME functions are used for
training and for inference inside the Streamlit app, so there is no
train/serve mismatch.

Pipeline (minute-level raw file -> model-ready matrix)
------------------------------------------------------
1. load_raw()            read the UCI ';'-separated file, '?' -> NaN
2. clean_raw()           parse timestamps, drop duplicate timestamps,
                         mark physically invalid readings as missing
3. aggregate_hourly()    minute -> hourly (only hours with enough valid minutes)
4. add_time_features()   cyclic hour / day-of-week encodings
5. Scaler                z-score scaling, fitted on TRAINING data only
6. chronological_split() train / validation / test by calendar date
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
RAW_COLUMNS = [
    "Date", "Time", "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]
NUMERIC_COLUMNS = RAW_COLUMNS[2:]

# Minimum number of valid minute readings (out of 60) for an hour to be kept.
MIN_VALID_MINUTES = 45

# Physical plausibility limits (anything outside is treated as an invalid reading)
VALID_RANGES = {
    "Global_active_power": (0.0, 20.0),     # kW  (household meter limit)
    "Global_reactive_power": (0.0, 5.0),    # kW
    "Voltage": (180.0, 280.0),              # V   (mains nominal 230-240 V)
    "Global_intensity": (0.0, 100.0),       # A
    "Sub_metering_1": (0.0, 200.0),         # Wh per minute
    "Sub_metering_2": (0.0, 200.0),
    "Sub_metering_3": (0.0, 200.0),
}

# Features given to the autoencoder (13) ------------------------------------
# Electrical features (9) + calendar context (4).
FEATURES = [
    "active_power_mean",    # average household demand in the hour (kW)
    "active_power_max",     # highest 1-minute demand in the hour (kW) -> spikes
    "reactive_power_mean",  # reactive demand (kVAr) -> inductive loads / faults
    "voltage_mean",         # supply voltage (V) -> supply quality
    "intensity_mean",       # current (A)
    "kitchen_wh",           # Sub_metering_1: dishwasher, oven, microwave (Wh/min)
    "laundry_wh",           # Sub_metering_2: washer, dryer, fridge, light (Wh/min)
    "heater_wh",            # Sub_metering_3: water heater + air conditioner (Wh/min)
    "unmetered_wh",         # active energy not covered by sub meters (Wh/min)
    "hour_sin", "hour_cos",  # time of day (cyclic)
    "dow_sin", "dow_cos",    # day of week (cyclic)
]

# Chronological split boundaries (inclusive start, exclusive end)
TRAIN_END = "2009-01-01"   # train: 16-Dec-2006 .. 31-Dec-2008
VAL_END = "2010-01-01"     # val  : 2009 (a full year -> every season seen)
                           # test : 2010-01-01 .. 26-Nov-2010


# ----------------------------------------------------------------------------
# 1-2. Loading and cleaning (minute level)
# ----------------------------------------------------------------------------
class DataValidationError(ValueError):
    """Raised with a user-friendly message when an input file is unusable."""


def load_raw(path_or_buffer) -> pd.DataFrame:
    """Read a raw UCI-format file (';' or ',' separated, '?' = missing)."""
    try:
        return _fast_read(path_or_buffer)
    except Exception as exc:  # noqa: BLE001
        raise DataValidationError(f"Could not read the file as CSV/TXT: {exc}") from exc


def _fast_read(path_or_buffer) -> pd.DataFrame:
    """Fast C-parser read. Separator is sniffed from the header line."""
    if hasattr(path_or_buffer, "seek"):
        head = path_or_buffer.readline()
        path_or_buffer.seek(0)
        head = head.decode("utf-8", "ignore") if isinstance(head, bytes) else head
    else:
        with open(path_or_buffer, "r", encoding="utf-8", errors="ignore") as fh:
            head = fh.readline()
    sep = ";" if head.count(";") >= head.count(",") else ","
    return pd.read_csv(path_or_buffer, sep=sep, na_values=["?", "", "NA", "nan"],
                       low_memory=False)


def validate_raw_columns(df: pd.DataFrame) -> None:
    """Check that a minute-level dataframe has the required UCI columns."""
    if df is None or df.empty:
        raise DataValidationError("The uploaded file is empty.")
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing) +
            ". Expected the UCI format: " + ", ".join(RAW_COLUMNS) + ".")


def clean_raw(df: pd.DataFrame, audit: dict | None = None) -> pd.DataFrame:
    """Parse timestamps, remove duplicates, flag invalid values as NaN.

    Returns a minute-level dataframe indexed by timestamp.
    `audit` (optional dict) is filled with record counts for documentation.
    """
    validate_raw_columns(df)
    a = audit if audit is not None else {}
    a["raw_records"] = int(len(df))

    ts = pd.to_datetime(df["Date"].astype(str).str.strip() + " " +
                        df["Time"].astype(str).str.strip(),
                        format="%d/%m/%Y %H:%M:%S", errors="coerce")
    bad_ts = int(ts.isna().sum())
    if bad_ts == len(df):
        raise DataValidationError(
            "No valid timestamps found. Date must be dd/mm/yyyy and Time hh:mm:ss.")
    a["unparseable_timestamps_dropped"] = bad_ts

    out = df[RAW_COLUMNS[2:]].apply(pd.to_numeric, errors="coerce")
    out.index = ts
    out = out[out.index.notna()]

    a["fully_duplicated_rows"] = int(df.duplicated().sum())
    dup_ts = int(out.index.duplicated().sum())
    a["duplicate_timestamps_dropped"] = dup_ts
    out = out[~out.index.duplicated(keep="first")].sort_index()

    a["missing_minutes_marker"] = int(out["Global_active_power"].isna().sum())
    invalid = 0
    for col, (lo, hi) in VALID_RANGES.items():
        bad = out[col].notna() & ((out[col] < lo) | (out[col] > hi))
        invalid += int(bad.sum())
        out.loc[bad, col] = np.nan
    a["invalid_values_set_to_nan"] = invalid
    a["minute_records_after_cleaning"] = int(len(out))
    a["minute_records_with_valid_power"] = int(out["Global_active_power"].notna().sum())
    return out


# ----------------------------------------------------------------------------
# 3. Hourly aggregation
# ----------------------------------------------------------------------------
def aggregate_hourly(minute_df: pd.DataFrame, audit: dict | None = None) -> pd.DataFrame:
    """Aggregate minute data to hourly features.

    Why hourly?  1-minute data (~2 M rows) is dominated by short appliance
    switching noise; hourly values reflect household behaviour, are easy to
    read for a user, and make the problem tractable.  Only hours with at least
    MIN_VALID_MINUTES valid readings are kept - hours with long meter outages
    are dropped rather than imputed so we never train on invented data.
    """
    a = audit if audit is not None else {}
    m = minute_df.copy()
    # active energy not measured by the three sub-meters (Wh per minute)
    m["unmetered"] = (m["Global_active_power"] * 1000 / 60
                      - m["Sub_metering_1"] - m["Sub_metering_2"] - m["Sub_metering_3"])
    m["unmetered"] = m["unmetered"].clip(lower=0)  # tiny negatives = rounding

    g = m.resample("1h")
    h = pd.DataFrame({
        "valid_minutes": g["Global_active_power"].count(),
        "active_power_mean": g["Global_active_power"].mean(),
        "active_power_max": g["Global_active_power"].max(),
        "reactive_power_mean": g["Global_reactive_power"].mean(),
        "voltage_mean": g["Voltage"].mean(),
        "intensity_mean": g["Global_intensity"].mean(),
        "kitchen_wh": g["Sub_metering_1"].mean(),
        "laundry_wh": g["Sub_metering_2"].mean(),
        "heater_wh": g["Sub_metering_3"].mean(),
        "unmetered_wh": g["unmetered"].mean(),
    })
    a["hours_in_span"] = int(len(h))
    keep = h["valid_minutes"] >= MIN_VALID_MINUTES
    a["hours_dropped_too_few_valid_minutes"] = int((~keep).sum())
    h = h[keep].copy()
    a["hourly_records_kept"] = int(len(h))
    # energy (kWh) consumed in the hour = mean kW x 1 h
    h["energy_kwh"] = h["active_power_mean"]
    h.index.name = "timestamp"
    return h


# ----------------------------------------------------------------------------
# 4. Calendar features
# ----------------------------------------------------------------------------
def add_time_features(h: pd.DataFrame) -> pd.DataFrame:
    """Cyclic encoding so that 23:00 is 'close' to 00:00 and Sunday to Monday."""
    h = h.copy()
    hour = h.index.hour.values
    dow = h.index.dayofweek.values
    h["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    h["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    h["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    h["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    h["hour"] = hour
    h["dayofweek"] = dow
    return h


def raw_to_hourly_features(df_raw: pd.DataFrame, audit: dict | None = None) -> pd.DataFrame:
    """Full raw -> hourly feature table (used by training AND the app)."""
    minute = clean_raw(df_raw, audit)
    hourly = aggregate_hourly(minute, audit)
    if hourly.empty:
        raise DataValidationError(
            f"No hour has at least {MIN_VALID_MINUTES} valid minute readings.")
    return add_time_features(hourly)


def validate_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an already-processed hourly CSV (timestamp + FEATURES)."""
    if df is None or df.empty:
        raise DataValidationError("The uploaded file is empty.")
    if "timestamp" in df.columns:
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        if df["timestamp"].isna().all():
            raise DataValidationError("Column 'timestamp' could not be parsed.")
        df = df.dropna(subset=["timestamp"]).set_index("timestamp")
    else:
        raise DataValidationError("Processed file needs a 'timestamp' column.")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise DataValidationError("Missing feature column(s): " + ", ".join(missing))
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=FEATURES)
    if df.empty:
        raise DataValidationError("No complete rows remain after removing missing values.")
    if "energy_kwh" not in df.columns:
        df["energy_kwh"] = df["active_power_mean"]
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    return df.sort_index()


def load_any(file, name: str = "") -> tuple[pd.DataFrame, dict]:
    """Accept either a raw UCI-format file or a processed hourly CSV."""
    try:
        df = _fast_read(file)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The uploaded file is empty.") from exc
    except Exception as exc:  # noqa: BLE001
        raise DataValidationError(f"Could not read the file as CSV/TXT: {exc}") from exc
    if df.empty:
        raise DataValidationError("The uploaded file is empty.")
    audit: dict = {}
    if all(c in df.columns for c in RAW_COLUMNS):
        return raw_to_hourly_features(df, audit), {"kind": "raw", **audit}
    if "timestamp" in df.columns:
        out = validate_hourly(df)
        return out, {"kind": "processed", "hourly_records_kept": int(len(out))}
    raise DataValidationError(
        "Unrecognised file. Upload either (a) a raw UCI file with columns "
        + ", ".join(RAW_COLUMNS) + " or (b) a processed hourly CSV with 'timestamp' + "
        "the 13 model features.")


# ----------------------------------------------------------------------------
# 5. Scaling
# ----------------------------------------------------------------------------
@dataclass
class Scaler:
    """Z-score scaler (mean/std stored as plain JSON - no pickle needed)."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Scaler":
        std = X.std(axis=0)
        std[std < 1e-8] = 1.0
        return cls(X.mean(axis=0), std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype("float32")

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Scaler":
        return cls(np.array(d["mean"]), np.array(d["std"]))


# ----------------------------------------------------------------------------
# 6. Chronological split + identification of "normal" training data
# ----------------------------------------------------------------------------
def chronological_split(h: pd.DataFrame):
    train = h[h.index < TRAIN_END]
    val = h[(h.index >= TRAIN_END) & (h.index < VAL_END)]
    test = h[h.index >= VAL_END]
    return train, val, test


def robust_context_profile(train: pd.DataFrame) -> pd.DataFrame:
    """Median and MAD of active power for every (weekend?, hour) context."""
    t = train.copy()
    t["wkend"] = (t["dayofweek"] >= 5).astype(int)
    prof = t.groupby(["wkend", "hour"])["active_power_mean"].agg(
        median="median",
        mad=lambda s: float(np.median(np.abs(s - np.median(s)))))
    prof["mad"] = prof["mad"].clip(lower=0.02)  # avoid divide-by-~0
    return prof


def robust_z(h: pd.DataFrame, prof: pd.DataFrame) -> np.ndarray:
    """Robust z-score of hourly power against its (weekend, hour) profile.

    Used (a) to identify clearly abnormal hours that must NOT be used as
    'normal' training data and (b) as the statistical baseline detector.
    """
    key = pd.MultiIndex.from_arrays([(h["dayofweek"] >= 5).astype(int), h["hour"]])
    med = prof["median"].reindex(key).values
    mad = prof["mad"].reindex(key).values
    return (h["active_power_mean"].values - med) / (1.4826 * mad)


def select_normal(h: pd.DataFrame, prof: pd.DataFrame, z_cut: float = 4.0):
    """Keep hours whose robust |z| <= z_cut as 'normal' (returns mask)."""
    return np.abs(robust_z(h, prof)) <= z_cut


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(path):
    with open(path) as fh:
        return json.load(fh)
