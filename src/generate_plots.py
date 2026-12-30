import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

os.makedirs("results/plots", exist_ok=True)

df = pd.read_csv("results/final_test_predictions.csv")

y = df["label"]
pred = df["prediction"]
scores = df["anomaly_score"]

# 1. Confusion matrix
cm = confusion_matrix(y, pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Clean", "Faulty"],
    yticklabels=["Clean", "Faulty"]
)
plt.title("LSTM Autoencoder - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("results/plots/confusion_matrix.png", dpi=300)
plt.close()

# 2. Fault-wise recall
faults = ["jump", "drift", "freeze"]
recalls = []

for fault in faults:
    subset = df[df["fault_type"] == fault]
    positive = subset[subset["label"] == 1]
    recalls.append(positive["prediction"].mean() * 100)

plt.figure(figsize=(7, 5))
bars = plt.bar(
    ["Jump", "Drift", "Freeze"],
    recalls
)
plt.bar_label(bars, fmt="%.1f%%")
plt.ylabel("Recall (%)")
plt.ylim(0, 100)
plt.title("Fault-wise Detection Recall")
plt.tight_layout()
plt.savefig("results/plots/fault_recall.png", dpi=300)
plt.close()

# 3. ROC curve
fpr, tpr, _ = roc_curve(y, scores)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], "--", label="Random baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - LSTM Autoencoder")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/plots/roc_curve.png", dpi=300)
plt.close()

# 4. Precision-recall curve
precision, recall, _ = precision_recall_curve(y, scores)
ap = average_precision_score(y, scores)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision, label=f"Average Precision = {ap:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - LSTM Autoencoder")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/plots/precision_recall.png", dpi=300)
plt.close()

print("GRAPH GENERATION COMPLETE")
for file in os.listdir("results/plots"):
    print("Saved:", file)
