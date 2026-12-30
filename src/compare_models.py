import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

models = {
    "Speed Threshold": "results/speed_baseline_predictions.csv",
    "LSTM Autoencoder": "results/final_test_predictions.csv"
}

rows = []

for name, path in models.items():
    df = pd.read_csv(path)
    y = df["label"]
    pred = df["prediction"]

    score_col = "max_speed_kmh" if name == "Speed Threshold" else "anomaly_score"
    scores = df[score_col]

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y, pred),
        "Fault Precision": precision_score(y, pred, zero_division=0),
        "Fault Recall": recall_score(y, pred, zero_division=0),
        "Fault F1": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, scores),
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp,
        "True Negatives": tn
    })

comparison = pd.DataFrame(rows)
comparison.to_csv("results/model_comparison.csv", index=False)

print(comparison.round(4).to_string(index=False))
print("\nSaved: results/model_comparison.csv")
