import pandas as pd
import numpy as np

df = pd.read_csv(
    "data/gps_clean.csv",
    parse_dates=["timestamp"]
)

results = []

def recalculate_features(group):
    group = group.copy()

    lat = np.radians(group["latitude"])
    lon = np.radians(group["longitude"])

    lat_prev = lat.shift()
    lon_prev = lon.shift()

    dlat = lat - lat_prev
    dlon = lon - lon_prev

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat_prev) * np.cos(lat)
        * np.sin(dlon / 2) ** 2
    )

    group["distance_m"] = (
        6371000 * 2 * np.arcsin(np.sqrt(a))
    )

    group["time_diff"] = (
        group["timestamp"].diff().dt.total_seconds()
    )

    group["time_diff"] = group["time_diff"].replace(0, np.nan)

    group["speed_kmh"] = (
        group["distance_m"] / group["time_diff"]
    ) * 3.6

    group["acceleration"] = (
        group["speed_kmh"].diff() / 3.6
    ) / group["time_diff"]

    y = np.sin(dlon) * np.cos(lat)

    x = (
        np.cos(lat_prev) * np.sin(lat)
        - np.sin(lat_prev) * np.cos(lat) * np.cos(dlon)
    )

    group["heading"] = (
        np.degrees(np.arctan2(y, x)) + 360
    ) % 360

    group["heading_change"] = (
        (group["heading"].diff() + 180) % 360
    ) - 180

    return group


for trajectory_id, group in df.groupby("trajectory_id"):

    group = group.sort_values("timestamp").copy()

    if len(group) < 100:
        continue

    start = len(group) // 3
    end = min(start + 30, len(group))

    # Clean copy
    clean = group.copy()
    clean["fault_type"] = "clean"
    clean["label"] = 0
    results.append(clean)

    # GPS jump
    jump = group.copy()
    jump.loc[jump.index[start:end], "latitude"] += 0.01
    jump.loc[jump.index[start:end], "longitude"] += 0.01
    jump["fault_type"] = "jump"
    jump["label"] = 0
    jump.loc[jump.index[start:end], "label"] = 1
    results.append(recalculate_features(jump))

    # Gradual GPS drift
    drift = group.copy()
    offsets = np.linspace(0.0001, 0.005, end - start)

    drift.loc[drift.index[start:end], "latitude"] += offsets
    drift.loc[drift.index[start:end], "longitude"] += offsets
    drift["fault_type"] = "drift"
    drift["label"] = 0
    drift.loc[drift.index[start:end], "label"] = 1
    results.append(recalculate_features(drift))

    # Frozen GPS
    freeze = group.copy()
    indices = freeze.index[start:end]

    freeze.loc[indices, "latitude"] = freeze.loc[
        indices[0], "latitude"
    ]
    freeze.loc[indices, "longitude"] = freeze.loc[
        indices[0], "longitude"
    ]

    freeze["fault_type"] = "freeze"
    freeze["label"] = 0
    freeze.loc[indices, "label"] = 1
    results.append(recalculate_features(freeze))


output = pd.concat(results, ignore_index=True)

output.to_csv("data/gps_faults.csv", index=False)

print("FAULT DATASET REGENERATED")
print("Total records:", len(output))
print("\nFault distribution:")
print(output["fault_type"].value_counts())
print("\nLabel distribution:")
print(output["label"].value_counts())
print("\nFeature statistics by fault:")
print(output.groupby("fault_type")["speed_kmh"].mean())
print("\nSaved: data/gps_faults.csv")
