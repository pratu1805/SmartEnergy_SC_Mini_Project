"""
Test suite for SmartEnergy.  Run from the project root:

    python -m tests.test_smartenergy          # runs everything, writes results/test_cases.json
    python -m pytest tests -q                 # (optional) same checks through pytest

Test cases 1-3 are built from REAL hours of the 2010 test period; cases 2 and 3
are controlled perturbations of a real hour (clearly labelled as such) because
the dataset contains no verified anomaly labels.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import preprocessing as pp
from src.anomaly_detection import AnomalyDetector

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "household_power_consumption.txt"

_det = AnomalyDetector()
_hourly = pp.validate_hourly(pd.read_csv(ROOT / "data" / "processed" / "hourly_features.csv"))
_test = _hourly[_hourly.index >= pp.VAL_END]
_scored = _det.score(_test)


def _one(row: pd.Series) -> pd.Series:
    return _det.score(row.to_frame().T.astype(float).set_axis([row.name])).iloc[0]


def _typical_evening_hour() -> pd.Series:
    """A real, unremarkable weekday-evening test hour (median error among 19:00 weekdays)."""
    c = _scored[(_scored.index.hour == 19) & (_scored.index.dayofweek < 5) & (~_scored.is_anomaly)]
    ts = c.reconstruction_error.sub(c.reconstruction_error.median()).abs().idxmin()
    return _test.loc[ts]


# ------------------------------------------------------------------ cases
def case_1_normal():
    row = _typical_evening_hour()
    r = _one(row)
    assert not bool(r.is_anomaly)
    return {"case": "1. Normal consumption (real hour)", "timestamp": str(row.name),
            "active_power_kw": round(float(row.active_power_mean), 3),
            "reconstruction_error": round(float(r.reconstruction_error), 4),
            "threshold": round(float(r.threshold), 4), "flagged": bool(r.is_anomaly)}


_LOADS = ("active_power_mean", "active_power_max", "intensity_mean", "reactive_power_mean",
          "unmetered_wh", "kitchen_wh", "laundry_wh", "heater_wh")


def _typical_night_hour() -> pd.Series:
    c = _scored[(_scored.index.hour == 3) & (~_scored.is_anomaly)]
    ts = c.reconstruction_error.sub(c.reconstruction_error.median()).abs().idxmin()
    return _test.loc[ts]


def _scale_loads(row: pd.Series, k: float) -> pd.Series:
    row = row.copy()
    for f in _LOADS:
        row[f] = row[f] * k
    row["energy_kwh"] = row["active_power_mean"]
    return row


def case_2_high_consumption():
    """A real 3 am hour whose load is multiplied by 10 (about 4 kW at night)."""
    base = _typical_night_hour()
    row = _scale_loads(base, 10.0)
    r = _one(row)
    assert bool(r.is_anomaly)
    # documented limitation: a *coherent* x4 scaling of an evening hour is NOT flagged
    ev = _one(_scale_loads(_typical_evening_hour(), 4.0))
    return {"case": "2. Unusually high consumption (real 3 am hour, all loads x10)",
            "timestamp": str(base.name),
            "active_power_kw_before": round(float(base.active_power_mean), 3),
            "active_power_kw_after": round(float(row.active_power_mean), 3),
            "reconstruction_error": round(float(r.reconstruction_error), 4),
            "threshold": round(float(r.threshold), 4), "flagged": bool(r.is_anomaly),
            "category": r.category, "also_flagged_by_baseline": bool(r.baseline_is_anomaly),
            "observed_limitation": {
                "description": "real evening hour with every load scaled x4 (consistent pattern, "
                               "~7 kW, above the dataset maximum)",
                "reconstruction_error": round(float(ev.reconstruction_error), 4),
                "flagged_by_autoencoder": bool(ev.is_anomaly),
                "flagged_by_baseline": bool(ev.baseline_is_anomaly)}}


def case_3_unusual_pattern():
    """A real 03:00 hour in which the water-heater circuit runs at evening-peak level."""
    c = _scored[(_scored.index.hour == 3) & (~_scored.is_anomaly)]
    ts = c.reconstruction_error.sub(c.reconstruction_error.median()).abs().idxmin()
    row = _test.loc[ts].copy()
    ev = _typical_evening_hour()
    row["heater_wh"], row["kitchen_wh"] = ev["heater_wh"] * 1.5, ev["kitchen_wh"] * 2
    row["active_power_mean"] = row["active_power_mean"] + 1.2
    row["active_power_max"] = row["active_power_max"] + 1.6
    row["intensity_mean"] = row["intensity_mean"] + 5
    row["energy_kwh"] = row["active_power_mean"]
    r = _one(row)
    base = _one(_test.loc[ts])
    assert bool(r.is_anomaly)
    return {"case": "3. Unusual pattern (real 3 am hour with heater/kitchen load at peak level)",
            "timestamp": str(ts), "active_power_kw_before": round(float(_test.loc[ts].active_power_mean), 3),
            "active_power_kw_after": round(float(row.active_power_mean), 3),
            "error_before": round(float(base.reconstruction_error), 4),
            "error_after": round(float(r.reconstruction_error), 4),
            "threshold": round(float(r.threshold), 4), "flagged": bool(r.is_anomaly),
            "category": r.category}


def sensitivity_sweep(n=500, seed=0):
    """Share of NORMAL real test hours flagged after scaling their load by k (synthetic stress test)."""
    rng = np.random.default_rng(seed)
    ok = _test.loc[_scored.index[~_scored.is_anomaly]]
    sample = ok.iloc[rng.choice(len(ok), n, replace=False)]
    out = {}
    base_out = {}
    for k in (1.0, 1.5, 2.0, 3.0, 5.0):
        d = sample.copy()
        for f in _LOADS:
            d[f] = d[f] * k
        d["energy_kwh"] = d["active_power_mean"]
        s = _det.score(d)
        out[f"x{k:g}"] = round(float(s.is_anomaly.mean() * 100), 1)
        base_out[f"x{k:g}"] = round(float(s.baseline_is_anomaly.mean() * 100), 1)
    return {"n_hours": n, "pct_flagged_after_scaling_load_autoencoder": out,
            "pct_flagged_after_scaling_load_baseline": base_out,
            "note": "synthetic perturbation of real normal hours - a sensitivity check, NOT accuracy"}


# ---------------------------------------------------------- input handling
def _expect_error(data: bytes, must_contain: str) -> dict:
    try:
        pp.load_any(io.BytesIO(data))
    except pp.DataValidationError as e:
        assert must_contain.lower() in str(e).lower(), str(e)
        return {"message": str(e)[:160], "handled": True}
    raise AssertionError("expected DataValidationError")


def test_invalid_inputs():
    res = {}
    hdr = ";".join(pp.RAW_COLUMNS)
    res["empty file"] = _expect_error(b"", "empty")
    res["header only"] = _expect_error((hdr + "\n").encode(), "empty")
    res["missing columns"] = _expect_error(b"a;b;c\n1;2;3\n", "unrecognised")
    res["bad timestamps"] = _expect_error(
        (hdr + "\nxx;yy;1;1;240;4;0;0;0\nzz;ww;1;1;240;4;0;0;0\n").encode(), "timestamp")
    res["all values missing ('?')"] = _expect_error(
        (hdr + "\n16/12/2006;17:24:00;?;?;?;?;?;?;?\n16/12/2006;17:25:00;?;?;?;?;?;?;?\n").encode(),
        "valid minute")
    res["processed file missing a feature"] = _expect_error(
        b"timestamp,active_power_mean\n2010-01-01 00:00:00,1.0\n", "feature")
    return res


def test_invalid_values_become_missing():
    hdr = ";".join(pp.RAW_COLUMNS)
    rows = [f"01/03/2010;10:{m:02d}:00;{'999' if m == 5 else '1.5'};0.1;{'50' if m == 6 else '240'};6;0;0;10"
            for m in range(60)]
    a: dict = {}
    pp.raw_to_hourly_features(pd.read_csv(io.StringIO(hdr + "\n" + "\n".join(rows)), sep=";"), a)
    assert a["invalid_values_set_to_nan"] == 2, a
    return {"invalid_values_set_to_nan": a["invalid_values_set_to_nan"], "handled": True}


def test_raw_path_matches_training_pipeline():
    """Raw UCI rows run through the app's preprocessing must reproduce the stored training features."""
    raw = pp.load_raw(RAW)
    d = pd.to_datetime(raw["Date"], format="%d/%m/%Y")
    sl = raw[(d >= "2010-03-01") & (d <= "2010-03-10")]
    buf = io.StringIO()
    sl.to_csv(buf, sep=";", index=False)
    out, meta = pp.load_any(io.BytesIO(buf.getvalue().encode()))
    ref = _hourly.reindex(out.index)
    diff = float(np.abs(out[pp.FEATURES].values - ref[pp.FEATURES].values).max())
    assert meta["kind"] == "raw" and diff < 1e-4, diff
    s1, s2 = _det.score(out), _det.score(ref)
    assert (s1.is_anomaly == s2.is_anomaly).all()
    return {"hours": int(len(out)), "max_abs_feature_diff_vs_training_features": diff,
            "identical_flags": True}


def test_keras_numpy_parity():
    npd = AnomalyDetector(force_numpy=True)
    d = float(np.abs(npd.score(_test).reconstruction_error.values - _scored.reconstruction_error.values).max())
    assert _det.backend in ("keras", "numpy") and d < 1e-4
    return {"backend_used": _det.backend, "max_abs_diff_keras_vs_numpy": d}


def test_app_launches_and_runs_every_page():
    from streamlit.testing.v1 import AppTest
    out = {}
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    out["Dashboard"] = "ok"
    for page in ("Consumption Analysis", "Anomaly Detection", "Insights"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, at.exception)
        out[page] = "ok"
    return out


# --------------------------------------------------------------------- main
def main():
    results = {
        "test_cases": [case_1_normal(), case_2_high_consumption(), case_3_unusual_pattern()],
        "sensitivity_sweep": sensitivity_sweep(),
        "invalid_input_handling": test_invalid_inputs(),
        "invalid_values_handling": test_invalid_values_become_missing(),
        "raw_vs_training_preprocessing": test_raw_path_matches_training_pipeline(),
        "keras_vs_numpy": test_keras_numpy_parity(),
        "streamlit_app_pages": test_app_launches_and_runs_every_page(),
    }
    out = ROOT / "results" / "test_cases.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
