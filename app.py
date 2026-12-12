from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import preprocessing as pp
from src import visualization as viz
from src.anomaly_detection import FEATURE_LABELS, AnomalyDetector

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed" / "hourly_features.csv"

st.set_page_config(page_title="SmartEnergy", page_icon=None, layout="wide")

st.markdown("""
<style>
:root { --navy:#1B2B4B; --teal:#0E8C8C; --bg:#F7F9FC; }
.stApp { background:#FFFFFF; }
html, body, [class*="css"] { font-family: 'Inter','Segoe UI',Arial,sans-serif; color:var(--navy); }
section[data-testid="stSidebar"] { background:var(--bg); border-right:1px solid #E6EAF0; }
h1, h2, h3 { color:var(--navy); letter-spacing:-0.01em; }
.hero { background:linear-gradient(100deg,#1B2B4B 0%,#14566B 60%,#0E8C8C 100%);
        padding:26px 30px; border-radius:12px; color:#fff; margin-bottom:18px; }
.hero h1 { color:#fff; margin:0 0 6px 0; font-size:1.7rem; }
.hero p { margin:0; opacity:.92; font-size:.97rem; max-width:900px; }
.card { background:var(--bg); border:1px solid #E6EAF0; border-radius:10px; padding:14px 18px; }
.card .lab { font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; color:#5B6B85; }
.card .val { font-size:1.65rem; font-weight:650; color:var(--navy); }
.card .sub { font-size:.8rem; color:#5B6B85; }
.card.alert .val { color:#C8453F; }
.note { border-left:4px solid var(--teal); background:var(--bg); padding:10px 16px;
        border-radius:0 8px 8px 0; font-size:.92rem; }
.stDownloadButton button, .stButton button { background:var(--navy); color:#fff; border:0;
        border-radius:8px; padding:.45rem 1.1rem; }
.stDownloadButton button:hover, .stButton button:hover { background:var(--teal); color:#fff; }
</style>
""", unsafe_allow_html=True)


def card(label, value, sub="", alert=False):
    st.markdown(f'<div class="card {"alert" if alert else ""}"><div class="lab">{label}</div>'
                f'<div class="val">{value}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading trained autoencoder ...")
def get_detector() -> AnomalyDetector:
    return AnomalyDetector()


@st.cache_data(show_spinner="Reading processed dataset ...")
def load_processed() -> pd.DataFrame:
    return pp.validate_hourly(pd.read_csv(PROCESSED))


@st.cache_data(show_spinner="Reading uploaded file and applying the training preprocessing ...")
def load_upload(data: bytes, name: str):
    return pp.load_any(io.BytesIO(data), name)


def run_detection(hourly: pd.DataFrame, thr: float) -> pd.DataFrame:
    return get_detector().score(hourly, threshold=thr)


# ---------------------------------------------------------------- startup
try:
    det = get_detector()
except Exception as exc:  # noqa: BLE001
    st.error(f"The trained model could not be loaded: {exc}")
    st.info("Run `python -m src.model_training` once to create the files in `models/`.")
    st.stop()

with st.sidebar:
    st.markdown("### SmartEnergy")
    page = st.radio("Navigate", ["Dashboard", "Consumption Analysis", "Anomaly Detection",
                                 "Insights"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Data source**")
    source = st.radio("Source", ["UCI processed dataset", "Upload CSV"],
                      label_visibility="collapsed")
    upload = None
    if source == "Upload CSV":
        upload = st.file_uploader(
            "Raw UCI file (.txt/.csv, ';' separated) or processed hourly CSV",
            type=["txt", "csv"])
    st.markdown("---")
    sens = st.select_slider("Alert sensitivity", options=["Strict", "Default", "Sensitive"],
                            value="Default",
                            help="Moves the threshold. Default = 99th percentile of validation error "
                                 "(saved with the model).")
    mult = {"Strict": 1.5, "Default": 1.0, "Sensitive": 0.6}[sens]
    thr = det.threshold * mult
    st.caption(f"Model backend: {det.backend}  |  threshold = {thr:.3f}")

# ---------------------------------------------------------------- data
try:
    if source == "Upload CSV":
        if upload is None:
            st.markdown('<div class="hero"><h1>SmartEnergy</h1><p>Upload a file in the sidebar, '
                        'or switch to the UCI processed dataset.</p></div>', unsafe_allow_html=True)
            st.info("Accepted: the original UCI household file (columns Date, Time, "
                    "Global_active_power, ...) or a processed hourly CSV.")
            st.stop()
        hourly, meta = load_upload(upload.getvalue(), upload.name)
    else:
        hourly, meta = load_processed(), {"kind": "processed"}
except pp.DataValidationError as exc:
    st.error(f"Input problem: {exc}")
    st.stop()
except Exception as exc:  # noqa: BLE001
    st.error(f"Unexpected error while reading the data: {exc}")
    st.stop()

if len(hourly) < 24:
    st.error("At least 24 valid hourly records are needed for a meaningful analysis "
             f"(found {len(hourly)}).")
    st.stop()

dmin, dmax = hourly.index.min().date(), hourly.index.max().date()

key = (source, getattr(upload, "name", None), str(hourly.index.min()), str(hourly.index.max()),
       len(hourly), round(thr, 5))
if st.session_state.get("ran_key") != key:
    # auto-run once for the current selection so the pages are never empty
    st.session_state["ran_key"] = key
    st.session_state["res"] = run_detection(hourly, thr)
res: pd.DataFrame = st.session_state["res"]
n_an = int(res.is_anomaly.sum())

st.markdown('<div class="hero"><h1>SmartEnergy</h1><p>Neural-network detection of '
            'unusual household electricity consumption, trained on the UCI Individual Household '
            'Electric Power Consumption dataset.</p></div>',
            unsafe_allow_html=True)

# ================================================================= pages
if page == "Dashboard":
    c = st.columns(4)
    with c[0]:
        card("Hours analysed", f"{len(res):,}", f"{res.index.min():%d %b %Y} - {res.index.max():%d %b %Y}")
    with c[1]:
        card("Normal hours", f"{len(res) - n_an:,}", f"{100 * (1 - n_an / len(res)):.1f}% of hours")
    with c[2]:
        card("Detected anomalies", f"{n_an:,}", f"{100 * n_an / len(res):.2f}% of hours", alert=True)
    with c[3]:
        card("Total energy", f"{res.energy_kwh.sum():,.0f} kWh", f"avg {res.active_power_kw.mean():.2f} kW")
    st.write("")
    a, b = st.columns([3, 2])
    a.plotly_chart(viz.fig_power_with_anomalies(res), use_container_width=True)
    b.plotly_chart(viz.fig_error_hist(res, thr), use_container_width=True)

    if meta.get("kind") == "raw":
        with st.expander("Preprocessing applied to your uploaded file"):
            st.json({k: v for k, v in meta.items() if k != "kind"})

elif page == "Consumption Analysis":
    freq = st.radio("Aggregation", ["Daily", "Weekly", "Monthly"], horizontal=True)
    f = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}[freq]
    st.plotly_chart(viz.fig_consumption_over_time(res, f), use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(viz.fig_hourly_profile(res), use_container_width=True)
    b.plotly_chart(viz.fig_heatmap(res), use_container_width=True)
    daily = res.energy_kwh.resample("D").sum()
    daily = daily[res.energy_kwh.resample("D").count() >= 20]
    st.subheader("Consumption statistics")
    s = st.columns(5)
    with s[0]: card("Mean power", f"{res.active_power_kw.mean():.2f} kW")
    with s[1]: card("Peak hourly power", f"{res.active_power_kw.max():.2f} kW", f"{res.active_power_kw.idxmax():%d %b %Y %H:%M}")
    with s[2]: card("Avg daily energy", f"{daily.mean():.1f} kWh", "days with >= 20 valid hours")
    with s[3]: card("Highest day", f"{daily.max():.1f} kWh", f"{daily.idxmax():%d %b %Y}")
    with s[4]: card("Lowest day", f"{daily.min():.1f} kWh", f"{daily.idxmin():%d %b %Y}")


elif page == "Anomaly Detection":
    st.plotly_chart(viz.fig_error_timeline(res, thr), use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(viz.fig_error_hist(res, thr), use_container_width=True)
    b.plotly_chart(viz.fig_power_with_anomalies(res), use_container_width=True)
    st.subheader("Detected anomalies")
    an = res[res.is_anomaly].sort_values("reconstruction_error", ascending=False)
    if an.empty:
        st.success("No hour exceeded the anomaly threshold in the selected period.")
    else:
        show = an[["active_power_kw", "expected_power_kw", "voltage_v", "reconstruction_error",
                   "severity", "category", "main_driver", "baseline_is_anomaly"]].copy()
        show["main_driver"] = show["main_driver"].map(lambda f: FEATURE_LABELS.get(f, f))
        show.columns = ["Actual power (kW)", "Expected power (kW)", "Voltage (V)",
                        "Reconstruction error", "Severity (x threshold)", "Category",
                        "Hardest to reconstruct", "Also flagged by baseline"]
        st.dataframe(show.round(3), use_container_width=True, height=330)
        csv = res.reset_index().rename(columns={"index": "timestamp"})
        st.download_button("Download full results (CSV)", csv.to_csv(index=False).encode(),
                           "smartenergy_results.csv", "text/csv")
        st.download_button("Download anomalies only (CSV)",
                           an.reset_index().to_csv(index=False).encode(),
                           "smartenergy_anomalies.csv", "text/csv")
        st.markdown("**Inspect one anomaly**")
        pick = st.selectbox("Timestamp", an.index, format_func=lambda t: f"{t:%d %b %Y %H:%M}")
        st.plotly_chart(viz.fig_actual_vs_expected(res, pick), use_container_width=True)

else:  # Insights
    an = res[res.is_anomaly]
    if an.empty:
        st.success("No anomalies detected - nothing to investigate for this selection.")
        st.stop()
    a, b = st.columns([3, 2])
    with a:
        st.plotly_chart(viz.fig_drivers(res, FEATURE_LABELS), use_container_width=True)
    with b:
        cat = an.category.value_counts()
        st.subheader("What was found")
        for k, v in cat.items():
            st.markdown(f"- **{k}**: {v} hour(s)")
        night = int(((an.index.hour >= 0) & (an.index.hour < 6)).sum())
        st.markdown(f"- **{night}** anomalous hour(s) fall between midnight and 6 am")
        hi = an[an.power_vs_expected == "above"]
        if len(hi):
            st.markdown(f"- Largest excess over expectation: "
                        f"**{(hi.active_power_kw - hi.expected_power_kw).max():.2f} kW** "
                        f"on {(hi.active_power_kw - hi.expected_power_kw).idxmax():%d %b %Y %H:%M}")