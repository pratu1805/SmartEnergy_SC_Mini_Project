"""
anomaly_detection.py
====================
Inference side of SmartEnergy: loads the trained autoencoder + preprocessing
information and scores hourly records by reconstruction error (MSE).

The same module is used by (a) model_training.py for evaluation and
(b) the Streamlit app. If TensorFlow cannot be imported (e.g. a broken
install) the saved weights (models/autoencoder_weights.npz) are used with a
plain-NumPy forward pass - mathematically identical, because the network is a
simple feed-forward ReLU MLP.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import preprocessing as pp

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

FEATURE_LABELS = {
    "active_power_mean": "overall power demand",
    "active_power_max": "peak (1-minute) demand",
    "reactive_power_mean": "reactive power",
    "voltage_mean": "supply voltage",
    "intensity_mean": "current draw",
    "kitchen_wh": "kitchen appliances (sub-meter 1)",
    "laundry_wh": "laundry / fridge / lighting circuit (sub-meter 2)",
    "heater_wh": "water heater / air-conditioner (sub-meter 3)",
    "unmetered_wh": "other un-metered loads",
    "hour_sin": "time of day", "hour_cos": "time of day",
    "dow_sin": "day of week", "dow_cos": "day of week",
}


class NumpyAutoencoder:
    """Forward pass of the saved Dense network (ReLU hidden, linear output)."""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        n = len([k for k in z.files if k.startswith("W")])
        self.W = [z[f"W{i}"] for i in range(n)]
        self.b = [z[f"b{i}"] for i in range(n)]

    def predict(self, X, verbose=0, batch_size=None):  # keras-like signature
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            a = a @ W + b
            if i < len(self.W) - 1:
                a = np.maximum(a, 0)
        return a


class AnomalyDetector:
    def __init__(self, models_dir: Path | str = MODELS_DIR, force_numpy: bool = False):
        models_dir = Path(models_dir)
        info_path = models_dir / "preprocessing_info.json"
        if not info_path.exists():
            raise FileNotFoundError(
                f"{info_path} not found. Run `python -m src.model_training` first.")
        self.info = pp.load_json(info_path)
        self.features = self.info["features"]
        self.scaler = pp.Scaler.from_dict(self.info["scaler"])
        self.threshold = float(self.info["ann_threshold"])
        self.baseline_threshold = float(self.info["baseline_threshold"])
        prof = pd.DataFrame.from_dict(self.info["context_profile"], orient="index")
        prof.index = pd.MultiIndex.from_tuples(
            [tuple(map(int, k.split("_"))) for k in prof.index], names=["wkend", "hour"])
        self.profile = prof
        self.backend = "numpy"
        self.model = None
        keras_path = models_dir / "trained_autoencoder.keras"
        if not force_numpy:
            try:
                import keras  # noqa: F401
                from tensorflow import keras as tfk
                self.model = tfk.models.load_model(keras_path, compile=False)
                self.backend = "keras"
            except Exception:  # noqa: BLE001  (fall back to NumPy weights)
                self.model = None
        if self.model is None:
            self.model = NumpyAutoencoder(models_dir / "autoencoder_weights.npz")

    # ------------------------------------------------------------------
    def reconstruct(self, hourly: pd.DataFrame):
        X = hourly[self.features].to_numpy(dtype="float64")
        Xs = self.scaler.transform(X)
        Xh = np.asarray(self.model.predict(Xs, verbose=0, batch_size=2048))
        return Xs, Xh

    def score(self, hourly: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        """Return one row per hour with ANN + baseline results."""
        thr = self.threshold if threshold is None else float(threshold)
        Xs, Xh = self.reconstruct(hourly)
        sq = (Xs - Xh) ** 2
        err = sq.mean(axis=1)
        z = pp.robust_z(hourly, self.profile)
        out = pd.DataFrame(index=hourly.index)
        out["active_power_kw"] = hourly["active_power_mean"].values
        out["energy_kwh"] = hourly["energy_kwh"].values
        out["voltage_v"] = hourly["voltage_mean"].values
        out["reconstruction_error"] = err
        out["threshold"] = thr
        out["is_anomaly"] = err > thr
        out["baseline_robust_z"] = z
        out["baseline_is_anomaly"] = np.abs(z) > self.baseline_threshold
        # --- explanation: which input feature the network failed to reconstruct
        top = np.argmax(sq, axis=1)
        out["main_driver"] = [self.features[i] for i in top]
        ap = self.features.index("active_power_mean")
        out["power_vs_expected"] = np.where(Xs[:, ap] > Xh[:, ap], "above", "below")
        out["expected_power_kw"] = (Xh[:, ap] * self.scaler.std[ap] + self.scaler.mean[ap])
        out["severity"] = err / thr
        out["category"] = [self._category(d, p) for d, p in
                           zip(out["main_driver"], out["power_vs_expected"])]
        return out

    @staticmethod
    def _category(driver: str, direction: str) -> str:
        if driver in ("active_power_mean", "active_power_max", "intensity_mean",
                      "reactive_power_mean"):
            return ("Unusually high demand" if direction == "above"
                    else "Unusually low demand")
        if driver == "voltage_mean":
            return "Supply voltage irregularity"
        if driver in ("kitchen_wh", "laundry_wh", "heater_wh", "unmetered_wh"):
            return "Unusual appliance-circuit usage"
        return "Unusual timing of usage"


def load_detector(**kw) -> AnomalyDetector:
    return AnomalyDetector(**kw)
