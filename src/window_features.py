import pandas as pd
import numpy as np

df = pd.read_csv(
    "data/gps_faults.csv",
    parse_dates=["timestamp"]
)

df = df.sort_values(
    ["trajectory_id", "fault_type", "timestamp"]
).reset_index(drop=True)

features = []

for (trajectory, fault), group in df.groupby(
    ["trajectory_id", "fault_type"]
):
    group = group.copy()

    group["zero_movement"] = (
        group["distance_m"].fillna(0) < 0.5
    ).astype(int)

    group["speed_std_10"] = (
        group["speed_kmh"].rolling(10, min_periods=1).std()
    )

    group["speed_mean_10"] = (
        group["speed_kmh"].rolling(10, min_periods=1).mean()
    )

    group["distance_std_10"] = (
        group["distance_m"].rolling(10, min_periods=1).std()
    )

    group["zero_movement_count_10"] = (
        group["zero_movement"].rolling(10, min_periods=1).sum()
    )

    group["heading_std_10"] = (
        group["heading_change"].rolling(10, min_periods=1).std()
    )

    features.append(group)

output = pd.concat(features, ignore_index=True)

output.to_csv(
    "data/gps_window_features.csv",
    index=False
)

print("WINDOW FEATURES CREATED")
print("Records:", len(output))
print("New features:")
print([
    "speed_std_10",
    "speed_mean_10",
    "distance_std_10",
    "zero_movement_count_10",
    "heading_std_10"
])

print("\nMissing values:")
print(output[
    [
        "speed_std_10",
        "speed_mean_10",
        "distance_std_10",
        "zero_movement_count_10",
        "heading_std_10"
    ]
].isna().sum())

print("\nSaved: data/gps_window_features.csv")
