import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results/plots", exist_ok=True)

df = pd.read_csv("data/gps_faults.csv")

# Choose one trajectory with sufficient observations.
trajectory_id = (
    df[df["fault_type"] == "clean"]
    .groupby("trajectory_id")
    .size()
    .sort_values(ascending=False)
    .index[0]
)

print("Selected trajectory:", trajectory_id)

faults = ["clean", "jump", "drift", "freeze"]

for fault in faults:
    subset = df[
        (df["trajectory_id"] == trajectory_id) &
        (df["fault_type"] == fault)
    ].copy()

    subset = subset.sort_values("timestamp").reset_index(drop=True)

    plt.figure(figsize=(8, 7))

    plt.plot(
        subset["longitude"],
        subset["latitude"],
        linewidth=1,
        label=f"{fault.title()} trajectory"
    )

    faulty = subset[subset["label"] == 1]

    if len(faulty):
        plt.scatter(
            faulty["longitude"],
            faulty["latitude"],
            color="red",
            s=15,
            label="Injected fault points",
            zorder=3
        )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(f"GPS Trajectory - {fault.title()}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = f"results/plots/trajectory_{fault}.png"
    plt.savefig(filename, dpi=300)
    plt.close()

    print("Saved:", filename)

print("\nTRAJECTORY VISUALISATIONS COMPLETE")
