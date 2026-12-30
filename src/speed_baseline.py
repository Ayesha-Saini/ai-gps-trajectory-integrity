import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

df = pd.read_csv("data/gps_faults.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

SEQ_LEN = 10

# Use exactly the same trajectory split as the LSTM evaluation.
ids = df["trajectory_id"].unique()

train_ids, remaining = train_test_split(
    ids, test_size=0.40, random_state=42
)

val_ids, test_ids = train_test_split(
    remaining, test_size=0.50, random_state=42
)

def make_speed_windows(data):
    scores, labels, fault_types = [], [], []

    for (tid, fault), group in data.groupby(
        ["trajectory_id", "fault_type"], sort=False
    ):
        group = group.sort_values("timestamp").reset_index(drop=True)

        speeds = group["speed_kmh"].to_numpy(dtype=float)
        point_labels = group["label"].to_numpy()
        times = group["timestamp"].diff().dt.total_seconds().to_numpy()

        for i in range(len(group) - SEQ_LEN + 1):
            end = i + SEQ_LEN
            intervals = times[i + 1:end]

            if len(intervals) and (
                np.any(~np.isfinite(intervals))
                or np.any(intervals <= 0)
                or np.any(intervals > 60)
            ):
                continue

            window_speeds = speeds[i:end]

            if not np.any(np.isfinite(window_speeds)):
                continue

            scores.append(np.nanmax(window_speeds))
            labels.append(int(point_labels[i:end].max()))
            fault_types.append(fault)

    return (
        np.asarray(scores),
        np.asarray(labels),
        np.asarray(fault_types)
    )

val_clean = df[
    (df["trajectory_id"].isin(val_ids)) &
    (df["fault_type"] == "clean")
]

test_data = df[df["trajectory_id"].isin(test_ids)]

val_scores, _, _ = make_speed_windows(val_clean)
test_scores, y_test, test_types = make_speed_windows(test_data)

# Threshold calibrated only on clean validation windows.
threshold = np.percentile(val_scores, 99)
predictions = (test_scores > threshold).astype(int)

print("SPEED-THRESHOLD BASELINE")
print("Train trajectories:", len(train_ids))
print("Validation trajectories:", len(val_ids))
print("Test trajectories:", len(test_ids))
print("Validation windows:", len(val_scores))
print("Test windows:", len(test_scores))
print("Threshold (km/h):", round(threshold, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Clean", "Faulty"],
    zero_division=0
))

print("ROC-AUC:", round(roc_auc_score(y_test, test_scores), 4))

print("\nFAULT-WISE TEST RECALL:")
for fault in ["jump", "drift", "freeze"]:
    subset = (test_types == fault) & (y_test == 1)
    recall = predictions[subset].mean() if subset.any() else 0
    print(f"{fault}: {recall:.4f}")

results = pd.DataFrame({
    "fault_type": test_types,
    "label": y_test,
    "prediction": predictions,
    "max_speed_kmh": test_scores
})

results.to_csv("results/speed_baseline_predictions.csv", index=False)
print("\nSaved: results/speed_baseline_predictions.csv")
