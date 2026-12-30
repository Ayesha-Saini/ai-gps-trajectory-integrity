import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, precision_recall_fscore_support
)

# Reproducibility
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Device:", DEVICE)

df = pd.read_csv("data/gps_window_features.csv")

FEATURES = [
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

# Split by original trajectory ID
trajectory_ids = df["trajectory_id"].unique()

train_ids, test_ids = train_test_split(
    trajectory_ids, test_size=0.25, random_state=42
)

train = df[
    (df["trajectory_id"].isin(train_ids)) &
    (df["fault_type"] == "clean")
].copy()

test = df[df["trajectory_id"].isin(test_ids)].copy()

# Preprocessing fitted only on clean training data
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train = scaler.fit_transform(imputer.fit_transform(train[FEATURES]))
X_test = scaler.transform(imputer.transform(test[FEATURES]))

X_train = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
X_test = torch.tensor(X_test, dtype=torch.float32, device=DEVICE)

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 12),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

model = Autoencoder(len(FEATURES)).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

# Train only on clean observations
model.train()

for epoch in range(30):
    optimizer.zero_grad()
    reconstructed = model(X_train)
    loss = criterion(reconstructed, X_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch + 1}/30 | Loss: {loss.item():.6f}")

# Reconstruction errors
model.eval()

with torch.no_grad():
    reconstructed = model(X_test)
    errors = torch.mean((X_test - reconstructed) ** 2, dim=1)
    anomaly_scores = errors.cpu().numpy()

# Threshold from clean training reconstruction errors
with torch.no_grad():
    train_reconstructed = model(X_train)
    train_errors = torch.mean(
        (X_train - train_reconstructed) ** 2, dim=1
    ).cpu().numpy()

threshold = np.percentile(train_errors, 98)
predictions = (anomaly_scores > threshold).astype(int)

y_test = test["label"].to_numpy()

print("\nAUTOENCODER EVALUATION")
print("Threshold:", threshold)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("\nClassification Report:")
print(classification_report(
    y_test, predictions,
    target_names=["Clean", "Faulty"],
    zero_division=0
))
print("ROC-AUC:", roc_auc_score(y_test, anomaly_scores))

test["prediction"] = predictions
test["anomaly_score"] = anomaly_scores

print("\nFAULT-WISE RECALL:")
for fault in ["jump", "drift", "freeze"]:
    subset = test[test["fault_type"] == fault]
    recall = (
        (subset["label"] == 1) &
        (subset["prediction"] == 1)
    ).sum() / (subset["label"] == 1).sum()

    print(f"{fault}: {recall:.4f}")

test.to_csv("results/autoencoder_predictions.csv", index=False)
torch.save(model.state_dict(), "models/gps_autoencoder.pth")

print("\nSaved: results/autoencoder_predictions.csv")
print("Saved: models/gps_autoencoder.pth")
