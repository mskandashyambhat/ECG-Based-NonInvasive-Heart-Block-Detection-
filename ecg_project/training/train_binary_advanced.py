import os
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader

from models.cnn_binary_residual import BinaryCNNResidual
from utils.dataset import create_data_loaders
from utils.focal_loss import FocalLoss


def calculate_class_weights(loader: DataLoader) -> torch.Tensor:
    label_count = [0, 0]
    for _, labels in loader:
        for label in labels:
            label_count[label] += 1

    total = sum(label_count)
    weights = [total / (2 * count) if count > 0 else 1.0 for count in label_count]
    return torch.tensor(weights, dtype=torch.float32)


class EarlyStopping:
    def __init__(self, patience: int = 5, delta: float = 0.0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def train_binary_classifier_advanced(
    data_dir: str,
    model_save_dir: str = "checkpoints",
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    train_split: float = 0.8,
    use_focal_loss: bool = True,
    num_leads: int = 1,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Using Focal Loss: {use_focal_loss}")
    print(f"Number of leads: {num_leads}")

    Path(model_save_dir).mkdir(parents=True, exist_ok=True)

    label_mapping = {"normal": 0, "heartblock": 1}
    train_loader, val_loader = create_data_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        train_split=train_split,
        label_mapping=label_mapping,
    )

    class_weights = calculate_class_weights(train_loader)
    print(f"Class weights: {class_weights}")

    model = BinaryCNNResidual(
        input_channels=num_leads, num_residual_blocks=2
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )

    if use_focal_loss:
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
    else:
        criterion = nn.BCELoss()

    early_stopping = EarlyStopping(patience=10)
    best_val_loss = float("inf")
    best_model_path = os.path.join(model_save_dir, "binary_residual_best.pt")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels = []

        for signals, labels in train_loader:
            signals = signals.to(device)
            labels = labels.to(device).float().unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(signals)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_preds.extend(outputs.detach().cpu().numpy().flatten())
            train_labels.extend(labels.detach().cpu().numpy().flatten())

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for signals, labels in val_loader:
                signals = signals.to(device)
                labels = labels.to(device).float().unsqueeze(1)

                outputs = model(signals)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                val_preds.extend(outputs.cpu().numpy().flatten())
                val_labels.extend(labels.cpu().numpy().flatten())

        avg_val_loss = val_loss / len(val_loader)

        train_acc = np.mean((np.array(train_preds) >= 0.5) == np.array(train_labels))
        val_acc = np.mean((np.array(val_preds) >= 0.5) == np.array(val_labels))

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f} | "
            f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}"
        )

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"  → Best model saved!")

        early_stopping(avg_val_loss)
        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    print(f"Training complete. Best model: {best_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train binary ECG classifier with residual blocks"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../../dataset",
        help="Path to dataset folder",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="checkpoints",
        help="Directory to save models",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--focal_loss", action="store_true", help="Use focal loss instead of BCE"
    )
    parser.add_argument("--num_leads", type=int, default=1, help="Number of ECG leads")

    args = parser.parse_args()

    train_binary_classifier_advanced(
        data_dir=args.data_dir,
        model_save_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_focal_loss=args.focal_loss,
        num_leads=args.num_leads,
    )
