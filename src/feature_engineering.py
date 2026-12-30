import pandas as pd
import numpy as np

df = pd.read_csv("data/gps_data.csv", parse_dates=["timestamp"])

print("Input columns:", df.columns.tolist())

results = []

for (user_id, trajectory_id), group in df.groupby(
    ["user_id", "trajectory_id"]
):
    group = group.sort_values("timestamp").copy()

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
    ).replace(0, np.nan)

    group["speed_kmh"] = (
        group["distance_m"] / group["time_diff"] * 3.6
    )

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

    results.append(group)

output = pd.concat(results, ignore_index=True)
output = output.replace([np.inf, -np.inf], np.nan)

output.to_csv("data/gps_features.csv", index=False)

print("\nFEATURE ENGINEERING COMPLETE")
print("Records:", len(output))
print("Trajectories:", output["trajectory_id"].nunique())
print("Users:", output["user_id"].nunique())
print("Columns:", output.columns.tolist())
