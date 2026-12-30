# AI-Based GPS Spoofing and Trajectory Integrity Detection Using Machine Learning

## 1. Project Overview

This project explores the detection of GPS trajectory anomalies using machine learning. It identifies potentially manipulated GPS tracks by learning normal movement patterns and detecting unusual movement sequences.

The project focuses on three types of synthetic GPS faults:
- **Position jump:** Sudden displacement in GPS coordinates.
- **Slow drift:** Gradual displacement from the original trajectory.
- **Frozen position:** GPS coordinates remain unchanged for a period.

All faults are synthetically generated on copies of genuine GPS trajectories. No real GPS devices or navigation systems are attacked.

## 2. Dataset

The project uses the Microsoft Research GeoLife GPS Trajectories 1.3 dataset.

- 100 original trajectory files initially selected.
- All selected files belong to User 000.
- 76 trajectories retained for fault generation.
- 349,912 records across clean and faulty trajectory variants.

The dataset contains latitude, longitude and timestamp information.

## 3. Processing Pipeline

1. Load GPS trajectory data.
2. Extract movement features, including distance, speed, acceleration and heading change.
3. Clean invalid coordinates and movement records.
4. Generate synthetic jump, drift and freeze faults.
5. Create 10-point movement sequences.
6. Train and evaluate anomaly detection models.

Original GPS sampling intervals are irregular. Windows crossing invalid intervals or gaps greater than 60 seconds are excluded. The data has not been fully resampled to a fixed five-second interval.

## 4. Features

The LSTM model uses:
- Distance travelled
- Speed
- Acceleration
- Heading change
- Zero-movement indicator

## 5. Models

### Speed-Threshold Baseline

A simple rule-based detector flags a sequence when its maximum recorded speed exceeds a threshold. The threshold is calibrated using the 99th percentile of clean validation sequences.

### LSTM Autoencoder

An LSTM-based sequence autoencoder is trained using clean GPS sequences only. It reconstructs movement sequences and uses reconstruction error as an anomaly score.

The anomaly threshold is selected using the 99th percentile of clean validation reconstruction errors.

## 6. Evaluation Method

The original trajectory IDs are split into:
- Training: 45 trajectories
- Validation: 15 trajectories
- Testing: 16 trajectories

The split uses random state 42. Clean training sequences are used to train the LSTM. Validation data is used for threshold selection, while the test set is reserved for final evaluation.

A sequence is labelled faulty if it contains at least one synthetically modified GPS point.

## 7. Final Test Results

| Metric | Speed Threshold | LSTM Autoencoder |
|---|---:|---:|
| Accuracy | 0.9698 | 0.9569 |
| Fault Precision | 0.5618 | 0.3383 |
| Fault Recall | 0.3068 | 0.3454 |
| Fault F1 | 0.3969 | 0.3418 |
| ROC-AUC | 0.6847 | 0.6131 |
| False Positives | 397 | 1,121 |
| False Negatives | 1,150 | 1,086 |

### LSTM Fault-Wise Recall

| Fault Type | Recall |
|---|---:|
| Jump | 0.5081 |
| Drift | 0.3038 |
| Freeze | 0.2242 |

The LSTM detects slightly more faulty sequences than the speed-threshold baseline, but the baseline achieves better precision, F1 and ROC-AUC.

The LSTM produced 56 merged false-positive events over approximately 18.42 clean test-driving hours, equivalent to approximately 3.04 false alarms per hour.

## 8. Limitations

- The selected original trajectories belong to only one GeoLife user. Results do not establish generalisation across different users.
- Faults are synthetic and do not represent every real-world GPS spoofing technique.
- Only one configured severity per fault type was evaluated.
- Original GPS sampling intervals are irregular and were not fully resampled.
- The test results show moderate detection performance, with false positives and missed faults.
- The results should not be interpreted as proof of real-world GPS spoofing detection capability.

## 9. Project Structure

```text
rt1-gps-integrity/
├── data/
│   ├── gps_data.csv
│   ├── gps_features.csv
│   ├── gps_clean.csv
│   ├── gps_faults.csv
│   └── gps_window_features.csv
├── models/
│   ├── gps_autoencoder.pth
│   ├── gps_sequence_autoencoder.pth
│   └── gps_final_lstm_autoencoder.pth
├── results/
│   ├── plots/
│   ├── final_project_summary.csv
│   ├── final_test_predictions.csv
│   ├── speed_baseline_predictions.csv
│   └── model_comparison.csv
├── src/
│   ├── load_data.py
│   ├── feature_engineering.py
│   ├── clean_data.py
│   ├── generate_faults.py
│   ├── window_features.py
│   ├── train_model.py
│   ├── train_autoencoder.py
│   ├── train_sequence_autoencoder.py
│   ├── final_evaluation.py
│   ├── speed_baseline.py
│   ├── compare_models.py
│   ├── generate_plots.py
│   └── plot_trajectories.py
└── README.md

