import os
import glob
import pandas as pd

DATA_DIR = "data/Geolife Trajectories 1.3/Data"
OUTPUT_FILE = "data/gps_data.csv"

files = sorted(
    glob.glob(os.path.join(DATA_DIR, "*", "Trajectory", "*.plt"))
)[:100]

all_data = []

for file_path in files:
    df = pd.read_csv(
        file_path,
        skiprows=6,
        header=None,
        names=[
            "latitude", "longitude", "zero",
            "altitude", "date_days", "date", "time"
        ]
    )

    df["trajectory_id"] = os.path.basename(file_path)
    df["user_id"] = file_path.split("/")[-3]

    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        errors="coerce"
    )

    all_data.append(df)

gps_data = pd.concat(all_data, ignore_index=True)

gps_data.to_csv(OUTPUT_FILE, index=False)

print("DATA LOADED SUCCESSFULLY")
print("Records:", len(gps_data))
print("Trajectories:", gps_data["trajectory_id"].nunique())
print("Users:", gps_data["user_id"].nunique())
print("Columns:", gps_data.columns.tolist())
