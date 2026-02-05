"""
LSTM Training Script for Multi-Modal Stress Detection

Trains an LSTM model on fused HRV + EDA features extracted
from wearable sensor data to predict physiological stress levels.

Supports:
- Classification (low / medium / high stress)
- Regression (continuous stress score)
"""

import os
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from models.lstm_model import StressLSTM
from utils.metrics import compute_metrics


# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------

class StressSequenceDataset(Dataset):
    """
    Dataset of temporal sequences of fused wearable features.
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        Args:
            features (np.ndarray): (N, T, F)
            labels (np.ndarray): (N,)
        """
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# ---------------------------------------------------------
# Utility
# ---------------------------------------------------------

def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------

def train(config_path: str = "configs/base.yaml"):
    cfg = load_config(config_path)

    device = cfg["project"]["device"]
    device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["project"]["seed"])

    # --------------------------------------------------
    # Load processed data
    # --------------------------------------------------
    X_train = np.load(
        os.path.join(cfg["dataset"]["processed_data_path"], "X_train.npy")
    )
    y_train = np.load(
        os.path.join(cfg["dataset"]["processed_data_path"], "y_train.npy")
    )

    X_val = np.load(
        os.path.join(cfg["dataset"]["processed_data_path"], "X_val.npy")
    )
    y_val = np.load(
        os.path.join(cfg["dataset"]["processed_data_path"], "y_val.npy")
    )

    train_dataset = StressSequenceDataset(X_train, y_train)
    val_dataset = StressSequenceDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------
    model = StressLSTM(
        input_dim=X_train.shape[-1],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
        bidirectional=cfg["model"]["bidirectional"],
        num_classes=cfg["training"]["num_classes"]
        if cfg["training"]["task"] == "classification"
        else None
    ).to(device)

    # --------------------------------------------------
    # Loss & Optimizer
    # --------------------------------------------------
    if cfg["training"]["task"] == "classification":
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"]
    )

    # --------------------------------------------------
    # Training Loop
    # --------------------------------------------------
    print("\n[Training] Starting LSTM training\n")

    best_val_f1 = 0.0
    os.makedirs(cfg["training"]["checkpoint_dir"], exist_ok=True)

    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        train_loss = 0.0

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            outputs = model(X)

            if cfg["training"]["task"] == "classification":
                loss = criterion(outputs, y.long())
            else:
                loss = criterion(outputs.squeeze(), y.float())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # --------------------------------------------------
        # Validation
        # --------------------------------------------------
        model.eval()
        preds, labels = [], []

        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                y = y.to(device)

                outputs = model(X)

                if cfg["training"]["task"] == "classification":
                    pred = torch.argmax(outputs, dim=1)
                else:
                    pred = outputs.squeeze()

                preds.append(pred.cpu())
                labels.append(y.cpu())

        preds = torch.cat(preds)
        labels = torch.cat(labels)

        metrics = compute_metrics(
            preds,
            labels,
            num_classes=cfg["training"]["num_classes"]
            if cfg["training"]["task"] == "classification"
            else None
        )

        print(
            f"[Epoch {epoch+1}/{cfg['training']['epochs']}] "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Acc: {metrics.get('accuracy', float('nan')):.4f} | "
            f"Val F1: {metrics.get('f1_macro', float('nan')):.4f}"
        )

        # Save best model
        if metrics.get("f1_macro", 0.0) > best_val_f1:
            best_val_f1 = metrics["f1_macro"]
            torch.save(
                model.state_dict(),
                os.path.join(
                    cfg["training"]["checkpoint_dir"],
                    "best_lstm_model.pth"
                )
            )

    print("\n[Training] Training completed")
    print(f"[Training] Best validation F1: {best_val_f1:.4f}")


if __name__ == "__main__":
    train()
