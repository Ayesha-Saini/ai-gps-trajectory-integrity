import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

df = pd.read_csv("data/gps_window_features.csv")

features = [
    "distance_m",
    "speed_kmh",
    "acceleration",
    "heading_change",
    "speed_std_10",
    "speed_mean_10",
    "distance_std_10",
    "zero_movement_count_10",
    "heading_std_10"
]

df[features] = df[features].replace(
    [np.inf, -np.inf], np.nan
)

# Split by original trajectory
ids = sorted(df["trajectory_id"].unique())

rng = np.random.default_rng(42)
rng.shuffle(ids)

split = int(len(ids) * 0.75)

train_ids = ids[:split]
test_ids = ids[split:]

train = df[df["trajectory_id"].isin(train_ids)]
test = df[df["trajectory_id"].isin(test_ids)]

# Train exclusively on clean data
X_train = train.loc[
    train["fault_type"] == "clean", features
]

X_test = test[features]
y_test = test["label"].astype(int)

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

model = IsolationForest(
    n_estimators=300,
    contamination=0.02,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train)

train_scores = model.decision_function(X_train)
test_scores = model.decision_function(X_test)

threshold = np.percentile(train_scores, 2)

predictions = (test_scores < threshold).astype(int)

print("IMPROVED MODEL EVALUATION")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Clean", "Faulty"],
    zero_division=0
))

print("\nROC-AUC:", roc_auc_score(y_test, -test_scores))

results = test[
    ["trajectory_id", "fault_type", "label"]
].copy()

results["prediction"] = predictions
results["anomaly_score"] = -test_scores

print("\nFault-wise recall:")

for fault in ["jump", "drift", "freeze"]:
    subset = results[results["fault_type"] == fault]
    recall = (
        subset.loc[subset["label"] == 1, "prediction"].mean()
    )
    print(fault, round(recall, 4))

results.to_csv(
    "results/improved_predictions.csv",
    index=False
)

print("\nSaved: results/improved_predictions.csv")
