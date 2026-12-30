import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

df = pd.read_csv("results/final_test_predictions.csv")

y = df["label"]
p = df["prediction"]
s = df["anomaly_score"]

summary = [
    ["Accuracy", accuracy_score(y, p)],
    ["Fault Precision", precision_score(y, p, zero_division=0)],
    ["Fault Recall", recall_score(y, p, zero_division=0)],
    ["Fault F1 Score", f1_score(y, p, zero_division=0)],
    ["ROC-AUC", roc_auc_score(y, s)],
    ["False Positives", int(((y == 0) & (p == 1)).sum())],
    ["False Negatives", int(((y == 1) & (p == 0)).sum())],
    ["True Positives", int(((y == 1) & (p == 1)).sum())],
    ["True Negatives", int(((y == 0) & (p == 0)).sum())],
    ["False Alarms Per Hour", 3.039]
]

for fault in ["jump", "drift", "freeze"]:
    subset = df[(df["fault_type"] == fault) & (df["label"] == 1)]
    summary.append([
        f"{fault.title()} Recall",
        subset["prediction"].mean()
    ])

result = pd.DataFrame(summary, columns=["Metric", "Value"])
result.to_csv("results/final_project_summary.csv", index=False)

print(result.to_string(index=False))
print("\nSaved: results/final_project_summary.csv")
