import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score
)

np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", DEVICE)

df = pd.read_csv("data/gps_faults.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["zero_movement"] = (
    df["distance_m"].notna() & (df["distance_m"] < 0.5)
).astype(int)

FEATURES = [
    "distance_m", "speed_kmh", "acceleration",
    "heading_change", "zero_movement"
]

SEQ_LEN = 10

# Split by original trajectory ID.
ids = df["trajectory_id"].unique()
train_ids, test_ids = train_test_split(
    ids, test_size=0.25, random_state=42
)

# Fit preprocessing only on clean training records.
train_clean = df[
    (df["trajectory_id"].isin(train_ids)) &
    (df["fault_type"] == "clean")
].copy()

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

imputer.fit(train_clean[FEATURES])
scaler.fit(imputer.transform(train_clean[FEATURES]))

def make_sequences(data):
    X, y, types = [], [], []

    for (tid, fault), group in data.groupby(
        ["trajectory_id", "fault_type"], sort=False
    ):
        group = group.sort_values("timestamp").reset_index(drop=True)

        values = scaler.transform(
            imputer.transform(group[FEATURES])
        )
        labels = group["label"].to_numpy()
        times = group["timestamp"].diff().dt.total_seconds().to_numpy()

        for i in range(len(group) - SEQ_LEN + 1):
            end = i + SEQ_LEN

            # Reject windows crossing original sampling gaps.
            intervals = times[i + 1:end]
            if len(intervals) and (
                np.any(~np.isfinite(intervals)) or
                np.any(intervals <= 0) or
                np.any(intervals > 60)
            ):
                continue

            X.append(values[i:end])
            y.append(int(labels[i:end].max()))
            types.append(fault)

    return np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(types)

train_data = df[
    (df["trajectory_id"].isin(train_ids)) &
    (df["fault_type"] == "clean")
].copy()

test_data = df[df["trajectory_id"].isin(test_ids)].copy()

X_train, _, _ = make_sequences(train_data)
X_test, y_test, fault_types = make_sequences(test_data)

print("Training sequences:", len(X_train))
print("Testing sequences:", len(X_test))
print("Faulty test sequences:", int(y_test.sum()))

X_train = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
X_test = torch.tensor(X_test, dtype=torch.float32, device=DEVICE)

class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, latent_dim=12):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.compress = nn.Linear(hidden_dim, latent_dim)
        self.expand = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        latent = self.compress(hidden[-1])
        repeated = self.expand(latent).unsqueeze(1).repeat(
            1, x.size(1), 1
        )
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)

model = LSTMAutoencoder(len(FEATURES)).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

# Mini-batch training, clean sequences only.
for epoch in range(30):
    model.train()
    order = torch.randperm(len(X_train), device=DEVICE)
    total_loss = 0

    for indices in order.split(256):
        batch = X_train[indices]
        optimizer.zero_grad()
        reconstructed = model(batch)
        loss = criterion(reconstructed, batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)

    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch {epoch + 1}/30 | "
            f"Loss: {total_loss / len(X_train):.6f}"
        )

model.eval()
with torch.no_grad():
    train_errors = []
    for batch in X_train.split(512):
        reconstructed = model(batch)
        train_errors.extend(
            ((batch - reconstructed) ** 2).mean(dim=(1, 2)).cpu().numpy()
        )

    test_errors = []
    for batch in X_test.split(512):
        reconstructed = model(batch)
        test_errors.extend(
            ((batch - reconstructed) ** 2).mean(dim=(1, 2)).cpu().numpy()
        )

train_errors = np.asarray(train_errors)
scores = np.asarray(test_errors)

threshold = np.percentile(train_errors, 98)
predictions = (scores > threshold).astype(int)

print("\nSEQUENCE AUTOENCODER EVALUATION")
print("Threshold:", threshold)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("\nClassification Report:")
print(classification_report(
    y_test, predictions,
    target_names=["Clean", "Faulty"],
    zero_division=0
))
print("ROC-AUC:", roc_auc_score(y_test, scores))

results = pd.DataFrame({
    "fault_type": fault_types,
    "label": y_test,
    "prediction": predictions,
    "anomaly_score": scores
})

print("\nFAULT-WISE RECALL:")
for fault in ["jump", "drift", "freeze"]:
    s = results[results["fault_type"] == fault]
    positives = s[s["label"] == 1]
    recall = positives["prediction"].mean() if len(positives) else 0
    print(f"{fault}: {recall:.4f}")

results.to_csv("results/sequence_autoencoder_predictions.csv", index=False)
torch.save(model.state_dict(), "models/gps_sequence_autoencoder.pth")

print("\nSaved sequence model and predictions.")
