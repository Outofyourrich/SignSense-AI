from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split


class WLASLLandmarkDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SignBiLSTM(nn.Module):
    def __init__(self, input_dim: int = 138, hidden_dim: int = 128, num_classes: int = 20):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        h = self.input_proj(x)
        lstm_out, _ = self.lstm(h)
        weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(lstm_out * weights, dim=1)
        return self.classifier(context)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"

    X = np.load(data_dir / "X_wlasl.npy")
    y = np.load(data_dir / "y_wlasl.npy")
    with open(data_dir / "wlasl_labels.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)

    num_classes = len(label_map)
    dataset = WLASLLandmarkDataset(X, y)

    val_size = max(1, int(0.15 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = SignBiLSTM(input_dim=X.shape[-1], hidden_dim=128, num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 21):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = model(batch_x).argmax(dim=1)
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)

        val_acc = (correct / total) * 100 if total else 0.0
        print(f"Epoch {epoch:02d} | Train Loss: {total_loss / max(1, len(train_loader)):.4f} | Val Acc: {val_acc:.1f}%")

    torch.save(model.state_dict(), base_dir / "wlasl_bilstm.pt")
    print("Saved trained weights to wlasl_bilstm.pt")
