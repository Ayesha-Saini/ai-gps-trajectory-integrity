import pandas as pd
import numpy as np

INPUT_FILE = "data/gps_features.csv"
OUTPUT_FILE = "data/gps_clean.csv"

df = pd.read_csv(INPUT_FILE, parse_dates=["timestamp"])

initial_records = len(df)

# Valid GPS coordinates
df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
].copy()

# Remove invalid or excessive time gaps
df = df[
    df["time_diff"].isna()
    | df["time_diff"].between(1, 60)
].copy()

# Remove implausible speeds
df = df[
    df["speed_kmh"].isna()
    | df["speed_kmh"].between(0, 180)
].copy()

df = df.replace([np.inf, -np.inf], np.nan)

df.to_csv(OUTPUT_FILE, index=False)

print("CLEANING COMPLETE")
print("Initial records:", initial_records)
print("Remaining records:", len(df))
print("Removed records:", initial_records - len(df))
print("Trajectories:", df["trajectory_id"].nunique())
print("Users:", df["user_id"].nunique())
print("\nSpeed statistics:")
print(df["speed_kmh"].describe())
print("\nSaved:", OUTPUT_FILE)
