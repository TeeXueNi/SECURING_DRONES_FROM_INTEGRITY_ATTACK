# Securing Drones from Integrity Attack

**Detecting GPS spoofing attacks on UAVs with a hybrid LSTM + XGBoost model**

Final Year Project 2 · Tee Xue Ni (243UT246WB) · Faculty of Information Science and Technology, Multimedia University

---

## Overview

A GPS spoofing attack feeds a drone fake position and velocity readings so that it slowly drifts off course. The drone's onboard IMU (accelerometer and gyroscope) is not affected, so the attack shows up as a mismatch between what the GPS reports and how the drone is actually moving.

This project detects that mismatch with a three-part hybrid model:

1. **LSTM motion predictor.** It is trained on normal flights only. From the last 50 samples (about 20 s) of GPS and IMU data, it predicts the next GPS position and velocity. Spoofed readings produce large prediction errors (residuals).
2. **XGBoost classifier.** It labels each time step as normal or spoofed, using the residuals and the current sensor readings as input.
3. **Weighted decision fusion.** It combines the LSTM anomaly score and the XGBoost probability into one decision. The fusion weight and decision threshold are tuned on a validation set.

For comparison, an **ablation model** is also trained. It has no residual step: an LSTM *classifier* plus an XGBoost model on the raw sensor readings, combined with the same fusion layer.

## Results

These are averages over 3 random seeds (42, 123, 456), measured on test flights that were never used for training:

| Model | Accuracy | Precision | Recall | F1 (± std) | False alarm rate | ROC-AUC |
|---|---|---|---|---|---|---|
| **Hybrid (ours)** | 99.70% | 0.9997 | 0.9946 | **0.9972** ± 0.0011 | **0.03%** | 0.9994 |
| Ablation (LSTM-cls + XGB) | 99.57% | 0.9972 | 0.9945 | 0.9959 ± 0.0036 | 0.30% | 0.9986 |

The next table shows how quickly each model raises an alarm once an attack starts:

| Model | Mean detection delay | F1 in the first 2 s of an attack |
|---|---|---|
| **Hybrid (ours)** | **2.4 s** (6.1 samples) | **0.915** |
| Ablation | 5.5 s (13.8 samples) | 0.873 |

- Both models detected every attacked test flight (30 of 30 across the three seeds).
- The median delay is 0 samples for both models. Most of the gap in mean delay comes from the hover trajectory.
- On the Colab CPU runtime, the full hybrid pipeline takes about 265 ms per sample. The XGBoost stage alone takes 1–3 ms.

![Sanity check: normal vs. spoofed square trajectory](assets/sanity_check.png)

*Square trajectory, normal vs. spoofed (0.5 m/s northward drift starting mid-flight). After the attack starts, GPS latitude and north velocity drift away from normal while the IMU signal stays unchanged. The detector learns this signature.*

## Repository structure

```
.
├── notebooks/
│   └── gps_spoofing_detection_pipeline.ipynb   # Colab notebook: builds the dataset, then runs both scripts
├── src/
│   ├── train_and_evaluate.py                   # Trains and evaluates the hybrid and ablation models
│   └── early_detection_analysis.py             # Detection-delay and early-window analysis
├── assets/
│   └── sanity_check.png                        # Figure used in this README
├── requirements.txt
└── README.md
```

## Pipeline

| Stage | File | Input | Output |
|---|---|---|---|
| 1. Build dataset | `notebooks/gps_spoofing_detection_pipeline.ipynb` | Raw GPS and IMU logs | `normal_master.csv`, `final_dataset.csv`, `sanity_check.png` |
| 2. Train and evaluate | `src/train_and_evaluate.py` | `final_dataset.csv` | Metrics, predictions, ROC curves, trained models |
| 3. Early-detection analysis | `src/early_detection_analysis.py` | `predictions_seed*.json` from stage 2 | Detection-delay and early-window tables and plots |

## Dataset

The flight data was self-collected in **PX4 SITL + Gazebo** and is hosted on Kaggle:

**https://www.kaggle.com/datasets/diixueni/gps-spoofing-dataset**

The Kaggle dataset contains:

- `final_dataset.csv`: the processed, ready-to-train dataset
- `raw/`: the original per-trajectory logs (`normal_<trajectory>.csv` for GPS, `normal_<trajectory>_imu.csv` for IMU)

### How it was built

There are four normal flights, one for each trajectory: **hover, line, square and triangle**. GPS is logged at 2.5 Hz. For each flight, the IMU data is aligned to the GPS timestamps.

Spoofed flights are created by adding a constant velocity offset to the GPS velocity and accumulating the matching position drift in latitude, longitude and altitude. The IMU data is left untouched. Three blocks of attacks are applied to every trajectory:

| Attack block | What varies | Values | Held fixed |
|---|---|---|---|
| Magnitude | Drift speed (north) | 0.1, 0.2, 0.5, 1.0 m/s | Attack starts at 50% of flight |
| Direction | Drift direction | N, E, Up, NE, NE+Up | 0.3 m/s, starts at 50% |
| Onset | When the attack starts | 0%, 25%, 50%, 75% of flight | 0.3 m/s north |

This gives **56 flights** (4 normal + 52 spoofed) and **312,438 rows**, split roughly 50/50 between normal and spoofed samples.

### Columns in `final_dataset.csv`

| Column | Description |
|---|---|
| `lat`, `lon`, `alt` | GPS position |
| `vel_n`, `vel_e`, `vel_d` | GPS velocity (north, east, down) |
| `dvel_x`, `dvel_y`, `dvel_z` | IMU delta-velocity |
| `dang_x`, `dang_y`, `dang_z` | IMU delta-angle |
| `label` | 0 = normal, 1 = spoofed |
| `timestamp`, `flight_id`, `trajectory` | Bookkeeping columns, not model features |

### Train / validation / test split

The data is split **by flight, not by row**, so each test flight is completely unseen during training. All normal flights go into the training set, because the LSTM predictor learns normal motion from them. Within each attack block, spoofed flights are split about 65% / 15% / 20% into train / validation / test.

## Getting started

### Requirements

- Python 3.10–3.12 (developed on Google Colab)
- The libraries in `requirements.txt`:

```bash
pip install -r requirements.txt
```

PX4 SITL (v1.14+) and Gazebo are only needed if you want to **regenerate the raw flight logs**. To reproduce the machine-learning results, you only need Python and the dataset.

### Option A: Google Colab (how the project was run)

1. Download the dataset from Kaggle and upload it to Google Drive:
   - Raw logs go in `MyDrive/dataset/`.
   - To skip dataset building, put `final_dataset.csv` directly in `MyDrive/dataset/processed/` instead.
2. Upload `src/train_and_evaluate.py` and `src/early_detection_analysis.py` to `MyDrive/dataset/processed/`.
3. Open `notebooks/gps_spoofing_detection_pipeline.ipynb` in Colab.
4. Run all cells. If you skipped dataset building, run only the Drive-mount cell and the two `%run` cells near the end.

### Option B: Run locally

1. **Train and evaluate.** Set `CONFIG["csv_path"]` at the top of `src/train_and_evaluate.py` to your copy of `final_dataset.csv`, then run:

   ```bash
   python src/train_and_evaluate.py
   ```

   Outputs are written to the current working directory:
   - `results_summary.csv`: metrics averaged across seeds
   - `results_full.json`: metrics for each seed
   - `predictions_seed{N}.json`: test-set predictions for each seed (used by stage 3)
   - `roc_curves.png`
   - Trained models: `hybrid_predictor_seed{N}.keras`, `hybrid_xgb_seed{N}.pkl`, `ablation_lstm_cls_seed{N}.keras`

2. **Early-detection analysis.** In `src/early_detection_analysis.py`, set `PRED_DIR` to the folder that holds the `predictions_seed*.json` files and `OUT_DIR` to where results should go. Both default to the Colab Drive paths. Then run:

   ```bash
   python src/early_detection_analysis.py
   ```

   Outputs:
   - `detection_latency_summary.csv` and `detection_latency_raw.csv`: how long after onset each attack is first detected
   - `early_window_summary.csv` and `early_window_raw.csv`: precision, recall and F1 in the first 2, 4 and 8 seconds of each attack
   - `B1_detection_latency.png` and `B3_early_window_f1.png`

### Main settings

All training settings are in the `CONFIG` dictionary at the top of `src/train_and_evaluate.py`. These include the window length (50 samples), the LSTM and XGBoost hyperparameters, the search grids for the fusion weight and threshold, and the random seeds.
