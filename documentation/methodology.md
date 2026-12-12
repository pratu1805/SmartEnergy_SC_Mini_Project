# B, D, E. Methodology, soft-computing technique and implementation

## B. Proposed system
```
raw UCI minute data -> clean/validate -> hourly features -> chronological split
 -> identify normal training hours -> z-score scaler (train only)
 -> autoencoder (13-32-16-6-16-32-13) trained on normal hours
 -> threshold = 99th percentile of validation reconstruction error
 -> score any hour: error > threshold => anomaly (+ main driver, category)
 -> Streamlit app (loads saved model + preprocessing, same code path)
```

## Input features (13) and why
| Feature | Why it helps |
|---|---|
| mean active power, max 1-minute power | overall demand and short spikes |
| mean reactive power | inductive loads, poor power factor |
| mean voltage | supply-quality problems, a grid- not household-side signal |
| mean current | demand in amperes |
| sub-meter 1, 2, 3 (Wh/min), un-metered energy | *which circuit* is responsible - lets the network learn that appliances normally co-occur |
| hour-of-day sin/cos, day-of-week sin/cos | "normal" depends on context (3 am vs 7 pm; weekday vs weekend); cyclic encoding keeps 23:00 near 00:00 |

## How "normal" training data is identified
The data has no anomaly labels, so we do not assume everything is normal. From the training years only we compute, for each (weekday/weekend, hour) context, the median and MAD of hourly power. Training hours with a robust z-score above 6 (`|power - median| / (1.4826 MAD)`) are excluded (632 of 17,841 hours, 3.5 %). This removes only strongly abnormal hours; the network still learns the usual variability. Validation hours are **not** filtered when choosing the threshold.

## D. Soft-computing technique
**Why ANN / autoencoder.** Normal behaviour is a non-linear, multi-variable pattern (sub-meters, voltage and time interact). An autoencoder learns it *without labels*, which fits this data. A linear PCA reference with the same 6-dimensional bottleneck reconstructs the test set 4x worse (MSE 0.213 vs 0.051), which shows the non-linearity is useful.

| Item | Setting |
|---|---|
| Architecture | Input 13 -> Dense 32 -> Dense 16 -> **Dense 6 (bottleneck)** -> Dense 16 -> Dense 32 -> Output 13 |
| Parameters | 2,163 (all trainable) |
| Activations | ReLU in all hidden layers, linear output (inputs are z-scored, so unbounded) |
| Loss | Mean Squared Error |
| Optimizer | Adam, learning rate 1e-3, halved on plateau (min 1e-5) |
| Batch size / epochs | 128 / up to 300 |
| Early stopping | patience 12 on validation loss, restore best weights (stopped after 205 epochs, best epoch 193) |
| Seed | 42 |
| Anomaly score | per-hour MSE between scaled input and reconstruction |
| Threshold | 99th percentile of validation (2009) reconstruction error = **0.4433** (an "alert budget" of about 1 %) |

The bottleneck forces the network to keep only the dominant structure of normal hours; unusual hours cannot be rebuilt accurately, so their error is high.

## Statistical baseline
Robust z-score of hourly power against its (weekend, hour) median/MAD profile; threshold = 99th percentile of |z| on the same validation data (9.55). It sees only active power, the autoencoder sees all 13 features.

## Evaluation without labels (and why no accuracy/F1)
There are no verified anomaly labels, so precision/recall/F1 are **not** reported. Used instead: reconstruction MSE per split (generalisation), flagged-rate stability from validation to test, month-by-month flag rates, comparison with PCA reconstruction, overlap with the baseline, per-feature error analysis, and clearly labelled synthetic perturbation tests (a sensitivity check, not accuracy).

## E. Implementation
* Python, TensorFlow/Keras (model), pandas/NumPy (data), Plotly + Matplotlib (charts), Streamlit (UI).
* `src/preprocessing.py` - loading, validation, cleaning, hourly features, scaler, split, normal-hour selection. Used by training **and** the app.
* `src/model_training.py` - full pipeline, evaluation, saving.
* `src/anomaly_detection.py` - `AnomalyDetector`: loads `models/trained_autoencoder.keras` and `models/preprocessing_info.json`, scores hours, adds explanation. If TensorFlow is unavailable it falls back to `models/autoencoder_weights.npz` and a NumPy forward pass (outputs verified identical).
* `src/visualization.py` - Plotly figures for the app and PNG figures for the report.
* `app.py` - four pages: Dashboard, Consumption Analysis, Anomaly Detection, Insights. Data source: processed UCI dataset or upload (raw UCI-format file or processed hourly CSV). Upload goes through `preprocessing.load_any`, i.e. exactly the training preprocessing, then through the saved model. Results are downloadable as CSV. Sidebar threshold multiplier (Strict 1.5x / Default / Sensitive 0.6x).
* The app never retrains; it only loads the saved files.
