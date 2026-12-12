"""
model_training.py
=================
End-to-end training + evaluation on the REAL UCI dataset.

Run from the project root:
    python -m src.model_training
Outputs: models/*, data/processed/hourly_features.csv, results/*
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import preprocessing as pp

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

# ---- Hyper-parameters (documented in documentation/methodology.md) -----------
ARCH = [13, 32, 16, 6, 16, 32, 13]      # input-32-16-[6]-16-32-output
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 300
PATIENCE = 12
THRESHOLD_PERCENTILE = 99.0              # alert budget on validation data
NORMAL_Z_CUT = 6.0                       # robust |z| above this is not 'normal'


def build_autoencoder(n_features: int):
    from tensorflow import keras
    from tensorflow.keras import layers
    inp = keras.Input(shape=(n_features,), name="hourly_features")
    x = layers.Dense(32, activation="relu", name="enc_1")(inp)
    x = layers.Dense(16, activation="relu", name="enc_2")(x)
    z = layers.Dense(6, activation="relu", name="bottleneck")(x)
    x = layers.Dense(16, activation="relu", name="dec_1")(z)
    x = layers.Dense(32, activation="relu", name="dec_2")(x)
    out = layers.Dense(n_features, activation="linear", name="reconstruction")(x)
    model = keras.Model(inp, out, name="SmartEnergy_Autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss="mse")
    return model


def pca_reconstruction_mse(Xtr, Xte, k=6):
    """Linear reference model with the same bottleneck size (k components)."""
    mu = Xtr.mean(0)
    _, _, vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    P = vt[:k]
    rec = (Xte - mu) @ P.T @ P + mu
    return ((Xte - rec) ** 2).mean(axis=1)


def main(raw_path: Path, out_root: Path = ROOT):
    t0 = time.time()
    import tensorflow as tf
    from tensorflow import keras
    tf.keras.utils.set_random_seed(SEED)

    models_dir, res_dir = out_root / "models", out_root / "results"
    (res_dir / "figures").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ data
    print(f"[1/7] Loading raw file {raw_path} ...")
    raw = pp.load_raw(raw_path)
    audit: dict = {"raw_columns": list(raw.columns)}
    hourly = pp.raw_to_hourly_features(raw, audit)
    first, last = hourly.index.min(), hourly.index.max()
    audit["period_start"], audit["period_end"] = str(first), str(last)
    del raw
    hourly.to_csv(out_root / "data" / "processed" / "hourly_features.csv",
                  index_label="timestamp", float_format="%.5f")
    print("      ", {k: v for k, v in audit.items() if k != "raw_columns"})

    # ----------------------------------------------------------------- split
    train, val, test = pp.chronological_split(hourly)
    audit.update(train_hours=len(train), val_hours=len(val), test_hours=len(test))
    print(f"[2/7] Chronological split  train={len(train)}  val={len(val)}  test={len(test)}")

    # ---------------------------------- identify 'normal' training observations
    prof = pp.robust_context_profile(train)
    normal_mask = pp.select_normal(train, prof, NORMAL_Z_CUT)
    train_n = train[normal_mask]
    val_n = val[pp.select_normal(val, prof, NORMAL_Z_CUT)]   # early-stopping only
    audit.update(train_hours_excluded_as_not_normal=int((~normal_mask).sum()),
                 train_hours_used_for_fitting=len(train_n),
                 val_hours_used_for_early_stopping=len(val_n))
    print(f"[3/7] Normal selection: kept {len(train_n)}/{len(train)} train hours "
          f"(|robust z| <= {NORMAL_Z_CUT})")

    # --------------------------------------------------------------- scaling
    scaler = pp.Scaler.fit(train_n[pp.FEATURES].to_numpy("float64"))   # train only
    Xtr = scaler.transform(train_n[pp.FEATURES].to_numpy("float64"))
    Xva_es = scaler.transform(val_n[pp.FEATURES].to_numpy("float64"))
    Xva = scaler.transform(val[pp.FEATURES].to_numpy("float64"))
    Xte = scaler.transform(test[pp.FEATURES].to_numpy("float64"))
    Xtr_all = scaler.transform(train[pp.FEATURES].to_numpy("float64"))

    # -------------------------------------------------------------- training
    model = build_autoencoder(len(pp.FEATURES))
    model.summary(print_fn=lambda s: print("      " + s))
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                        restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5,
                                            min_lr=1e-5)]
    print("[4/7] Training ...")
    hist = model.fit(Xtr, Xtr, validation_data=(Xva_es, Xva_es), epochs=MAX_EPOCHS,
                     batch_size=BATCH_SIZE, shuffle=True, callbacks=cb, verbose=2)
    history = {k: [float(x) for x in v] for k, v in hist.history.items()}
    pp.save_json(history, res_dir / "training_history.json")
    best_epoch = int(np.argmin(history["val_loss"]) + 1)

    # ------------------------------------------------- threshold (validation)
    def err(X):
        return ((X - model.predict(X, verbose=0, batch_size=2048)) ** 2).mean(axis=1)

    e_tr, e_va, e_te = err(Xtr_all), err(Xva), err(Xte)
    thr = float(np.percentile(e_va, THRESHOLD_PERCENTILE))
    z_va = pp.robust_z(val, prof)
    base_thr = float(np.percentile(np.abs(z_va), THRESHOLD_PERCENTILE))
    print(f"[5/7] ANN threshold (p{THRESHOLD_PERCENTILE:g} of validation error) = {thr:.4f}; "
          f"baseline |z| threshold = {base_thr:.3f}")

    # ------------------------------------------------------------- save model
    model.save(models_dir / "trained_autoencoder.keras")
    wts = {}
    dense = [l for l in model.layers if l.__class__.__name__ == "Dense"]
    for i, l in enumerate(dense):
        w, b = l.get_weights()
        wts[f"W{i}"], wts[f"b{i}"] = w, b
    np.savez(models_dir / "autoencoder_weights.npz", **wts)
    info = {
        "features": pp.FEATURES, "scaler": scaler.to_dict(),
        "ann_threshold": thr, "baseline_threshold": base_thr,
        "threshold_rule": f"{THRESHOLD_PERCENTILE:g}th percentile of validation reconstruction error",
        "context_profile": {f"{a}_{b}": r for (a, b), r in
                            prof.to_dict("index").items()},
        "split": {"train": f"< {pp.TRAIN_END}", "validation": f"{pp.TRAIN_END} .. < {pp.VAL_END}",
                  "test": f">= {pp.VAL_END}"},
        "normal_z_cut": NORMAL_Z_CUT, "min_valid_minutes": pp.MIN_VALID_MINUTES,
        "architecture": ARCH, "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS, "early_stopping_patience": PATIENCE, "seed": SEED,
        "epochs_run": len(history["loss"]), "best_epoch": best_epoch,
    }
    pp.save_json(info, models_dir / "preprocessing_info.json")

    # -------------------------------------------- evaluation using the SAVED model
    print("[6/7] Evaluating the saved model ...")
    from .anomaly_detection import AnomalyDetector
    det = AnomalyDetector(models_dir)
    res = pd.concat([det.score(train).assign(split="train"),
                     det.score(val).assign(split="validation"),
                     det.score(test).assign(split="test")])
    assert det.backend == "keras", "expected the .keras model to load"
    np_det = AnomalyDetector(models_dir, force_numpy=True)
    parity = float(np.abs(np_det.score(test)["reconstruction_error"].values - e_te).max())

    pca_te = pca_reconstruction_mse(Xtr, Xte, k=6)
    metrics = {"splits": {}}
    for name, e, d in (("train", e_tr, res[res.split == "train"]),
                       ("validation", e_va, res[res.split == "validation"]),
                       ("test", e_te, res[res.split == "test"])):
        metrics["splits"][name] = {
            "hours": int(len(e)), "mse_mean": float(e.mean()), "mse_median": float(np.median(e)),
            "mse_p95": float(np.percentile(e, 95)), "mse_p99": float(np.percentile(e, 99)),
            "ann_flagged": int(d.is_anomaly.sum()),
            "ann_flagged_pct": float(100 * d.is_anomaly.mean()),
            "baseline_flagged": int(d.baseline_is_anomaly.sum()),
            "baseline_flagged_pct": float(100 * d.baseline_is_anomaly.mean()),
        }
    t = res[res.split == "test"]
    a, b = t.is_anomaly.values, t.baseline_is_anomaly.values
    inter, union = int((a & b).sum()), int((a | b).sum())
    metrics["test_comparison"] = {
        "ann_only": int((a & ~b).sum()), "baseline_only": int((~a & b).sum()),
        "both": inter, "jaccard_overlap": inter / union if union else None,
        "pca6_mse_mean_test": float(pca_te.mean()),
        "ann_mse_mean_test": float(e_te.mean()),
        "mean_predictor_mse_test_(scaled units)": float((Xte ** 2).mean()),
        "ann_vs_numpy_backend_max_abs_diff": parity,
    }
    # flagged rate by calendar month for the test year (shows drift / seasonality)
    tm = t.copy()
    tm["month"] = tm.index.month
    metrics["test_flagged_pct_by_month"] = {
        int(m): float(100 * g.is_anomaly.mean()) for m, g in tm.groupby("month")}
    metrics["training"] = {"epochs_run": len(history["loss"]), "best_epoch": best_epoch,
                           "final_train_loss": history["loss"][-1],
                           "best_val_loss": float(min(history["val_loss"])),
                           "seconds_total": round(time.time() - t0, 1)}
    metrics["threshold"] = {"ann": thr, "baseline_abs_robust_z": base_thr,
                            "rule": info["threshold_rule"]}
    # which features drive flagged hours on the test set
    metrics["test_main_driver_counts"] = t[t.is_anomaly].main_driver.value_counts().to_dict()
    metrics["test_category_counts"] = t[t.is_anomaly].category.value_counts().to_dict()
    pp.save_json(metrics, res_dir / "evaluation_metrics.json")
    pp.save_json(audit, res_dir / "data_audit.json")
    res.to_csv(res_dir / "all_scored_hours.csv", index_label="timestamp", float_format="%.5f")
    t[t.is_anomaly].sort_values("reconstruction_error", ascending=False).to_csv(
        res_dir / "test_anomalies.csv", index_label="timestamp", float_format="%.5f")

    # ---------------------------------------------------------------- figures
    print("[7/7] Figures ...")
    from . import visualization as viz
    viz.save_training_figures(history, e_va, e_te, thr, res, res_dir / "figures")
    print(json.dumps(metrics, indent=2))
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "household_power_consumption.txt"))
    args = ap.parse_args()
    main(Path(args.raw))
