"""
visualization.py
================
Plotly figures (used by the Streamlit app) and Matplotlib figures (saved as
PNG for the report). Navy / teal palette; anomalies in a muted red.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

NAVY, TEAL, RED, GREY, LIGHT = "#1B2B4B", "#0E8C8C", "#C8453F", "#8A94A6", "#E6EAF0"

_LAYOUT = dict(template="plotly_white", font=dict(family="Inter, Segoe UI, Arial", size=13,
               color=NAVY), margin=dict(l=50, r=20, t=80, b=45), height=380,
               legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
               title=dict(x=0.0, y=0.96, font=dict(size=15)))


def _style(fig, title, ytitle=None, xtitle=None, height=None):
    fig.update_layout(title=title, **{k: v for k, v in _LAYOUT.items() if k != "title"})
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(title=xtitle, showgrid=False)
    fig.update_yaxes(title=ytitle, gridcolor=LIGHT)
    return fig


# ------------------------------------------------------------------ analysis
def fig_consumption_over_time(res: pd.DataFrame, freq: str = "D"):
    """Energy consumed (kWh) aggregated by day / week / month."""
    s = res["energy_kwh"].resample(freq).sum(min_count=1)
    label = {"D": "Daily", "W": "Weekly", "ME": "Monthly"}[freq]
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines",
                               line=dict(color=TEAL, width=1.6), name=f"{label} kWh"))
    return _style(fig, f"{label} electricity consumption", "Energy (kWh)")


def fig_hourly_profile(res: pd.DataFrame):
    d = res.assign(hour=res.index.hour, wk=np.where(res.index.dayofweek >= 5, "Weekend", "Weekday"))
    p = d.groupby(["wk", "hour"])["active_power_kw"].mean().unstack(0)
    fig = go.Figure()
    for col, colr in (("Weekday", NAVY), ("Weekend", TEAL)):
        if col in p:
            fig.add_trace(go.Scatter(x=p.index, y=p[col], mode="lines+markers", name=col,
                                     line=dict(color=colr, width=2.2), marker=dict(size=5)))
    fig = _style(fig, "Average load by hour of day", "Mean power (kW)", "Hour of day")
    fig.update_xaxes(dtick=2)
    return fig


def fig_heatmap(res: pd.DataFrame):
    d = res.assign(hour=res.index.hour, dow=res.index.dayofweek)
    p = d.pivot_table(index="dow", columns="hour", values="active_power_kw", aggfunc="mean")
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig = go.Figure(go.Heatmap(z=p.values, x=p.columns, y=[days[i] for i in p.index],
                               colorscale=[[0, "#F4F8FB"], [0.5, TEAL], [1, NAVY]],
                               colorbar=dict(title="kW")))
    return _style(fig, "Average load: day of week x hour", None, "Hour of day")


def fig_monthly_box(res: pd.DataFrame):
    m = res.resample("ME")["energy_kwh"].sum()
    m = m[res["energy_kwh"].resample("ME").count() > 500]  # only well-covered months
    fig = go.Figure(go.Bar(x=m.index.strftime("%b %Y"), y=m.values, marker_color=NAVY))
    return _style(fig, "Monthly energy (complete months only)", "Energy (kWh)")


# ------------------------------------------------------------------ anomalies
def fig_error_timeline(res: pd.DataFrame, thr: float):
    ok, an = res[~res.is_anomaly], res[res.is_anomaly]
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=ok.index, y=ok.reconstruction_error, mode="markers",
                               marker=dict(size=3, color=TEAL, opacity=0.5), name="Normal"))
    fig.add_trace(go.Scattergl(x=an.index, y=an.reconstruction_error, mode="markers",
                               marker=dict(size=5, color=RED), name="Anomaly"))
    fig.add_hline(y=thr, line=dict(color=NAVY, dash="dash"),
                  annotation_text=f"threshold = {thr:.3f}", annotation_position="top left")
    fig = _style(fig, "Reconstruction error of every hour", "MSE (log scale)")
    fig.update_yaxes(type="log")
    return fig


def fig_error_hist(res: pd.DataFrame, thr: float):
    e = np.log10(res.reconstruction_error.clip(lower=1e-6))
    fig = go.Figure(go.Histogram(x=e, nbinsx=80, marker_color=TEAL, name="Hours"))
    fig.add_vline(x=np.log10(thr), line=dict(color=RED, dash="dash"),
                  annotation_text="threshold", annotation_position="top")
    return _style(fig, "Distribution of reconstruction error", "Number of hours",
                  "log10(reconstruction error)")


def fig_power_with_anomalies(res: pd.DataFrame):
    an = res[res.is_anomaly]
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=res.index, y=res.active_power_kw, mode="lines",
                               line=dict(color=GREY, width=1), name="Hourly power"))
    fig.add_trace(go.Scattergl(x=an.index, y=an.active_power_kw, mode="markers",
                               marker=dict(size=7, color=RED), name="Anomaly"))
    return _style(fig, "Hourly power with detected anomalies", "Power (kW)")


def fig_drivers(res: pd.DataFrame, labels: dict):
    an = res[res.is_anomaly]
    c = an["main_driver"].map(lambda f: labels.get(f, f)).value_counts().sort_values()
    fig = go.Figure(go.Bar(x=c.values, y=c.index, orientation="h", marker_color=NAVY))
    return _style(fig, "Feature the network reconstructed worst (per anomaly)", None,
                  "Number of anomalous hours", height=max(280, 40 * len(c) + 120))


def fig_actual_vs_expected(res: pd.DataFrame, ts, window_h: int = 36):
    ts = pd.Timestamp(ts)
    w = res[(res.index >= ts - pd.Timedelta(hours=window_h)) &
            (res.index <= ts + pd.Timedelta(hours=window_h))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w.index, y=w.active_power_kw, name="Actual", mode="lines+markers",
                             line=dict(color=NAVY, width=2), marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=w.index, y=w.expected_power_kw, name="Expected by model",
                             mode="lines", line=dict(color=TEAL, width=2, dash="dot")))
    fig.add_vline(x=ts, line=dict(color=RED, dash="dash"))
    return _style(fig, "Actual vs model-expected power around the selected hour", "Power (kW)")


# ------------------------------------------------------------ report figures
def save_training_figures(history, e_val, e_test, thr, res, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["loss"], color=NAVY, label="Training loss")
    ax.plot(history["val_loss"], color=TEAL, label="Validation loss")
    ax.set(xlabel="Epoch", ylabel="MSE (scaled units)", title="Autoencoder training curve")
    ax.set_yscale("log"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out_dir / "loss_curve.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-4, 2, 80)
    ax.hist(np.log10(np.clip(e_val, 1e-6, None)), bins=bins, alpha=.7, color=TEAL,
            density=True, label="Validation (2009)")
    ax.hist(np.log10(np.clip(e_test, 1e-6, None)), bins=bins, alpha=.55, color=NAVY,
            density=True, label="Test (2010)")
    ax.axvline(np.log10(thr), color=RED, ls="--", label=f"Threshold = {thr:.3f}")
    ax.set(xlabel="log10(reconstruction error)", ylabel="Density",
           title="Reconstruction-error distribution and threshold")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out_dir / "error_distribution.png", dpi=160); plt.close(fig)

    t = res[res.split == "test"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ok, an = t[~t.is_anomaly], t[t.is_anomaly]
    ax.scatter(ok.index, ok.reconstruction_error, s=3, color=TEAL, alpha=.5, label="Normal")
    ax.scatter(an.index, an.reconstruction_error, s=10, color=RED, label="Anomaly")
    ax.axhline(thr, color=NAVY, ls="--", label="Threshold")
    ax.set_yscale("log")
    ax.set(ylabel="Reconstruction error (MSE)", title="Test period (2010): hourly reconstruction error")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout(); fig.savefig(out_dir / "test_error_timeline.png", dpi=160); plt.close(fig)
