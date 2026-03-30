import os
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader

from models.cnn_bilstm_attention import CNNBiLSTMAttention
from utils.dataset import create_data_loaders
from utils.focal_loss import FocalLossMulticlass


def calculate_class_weights_multiclass(loader: DataLoader, num_classes: int = 6) -> torch.Tensor:
    label_count = [0] * num_classes
    for _, labels in loader:
        for label in labels:
            label_count[label] += 1

    total = sum(label_count)
    weights = [
        total / (num_classes * count) if count > 0 else 1.0 for count in label_count
    ]
    return torch.tensor(weights, dtype=torch.float32)


class EarlyStopping:
    def __init__(self, patience: int = 10, delta: float = 0.0):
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


def train_multiclass_classifier_advanced(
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

    label_mapping = {
        "normal": 0,
        "lbbb": 1,
        "rbbb": 2,
        "av_block_1st": 3,
        "av_block_2nd": 4,
        "av_block_3rd": 5,
    }
    num_classes = len(label_mapping)

    train_loader, val_loader = create_data_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        train_split=train_split,
        label_mapping=label_mapping,
    )

    class_weights = calculate_class_weights_multiclass(train_loader, num_classes)
    print(f"Class weights: {class_weights}")

    model = CNNBiLSTMAttention(
        input_channels=num_leads, num_classes=num_classes
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )

    if use_focal_loss:
        criterion = FocalLossMulticlass(alpha=0.25, gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    early_stopping = EarlyStopping(patience=15)
    best_val_loss = float("inf")
    best_model_path = os.path.join(model_save_dir, "multiclass_bilstm_best.pt")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels = []

        for signals, labels in train_loader:
            signals = signals.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(signals)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_preds.extend(outputs.detach().cpu().numpy())
            train_labels.extend(labels.detach().cpu().numpy())

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for signals, labels in val_loader:
                signals = signals.to(device)
                labels = labels.to(device)

                outputs = model(signals)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                val_preds.extend(outputs.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)

        train_pred_classes = np.argmax(np.array(train_preds), axis=1)
        train_acc = np.mean(train_pred_classes == np.array(train_labels))

        val_pred_classes = np.argmax(np.array(val_preds), axis=1)
        val_acc = np.mean(val_pred_classes == np.array(val_labels))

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
        description="Train multi-class ECG classifier with BiLSTM + Attention"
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
        "--focal_loss", action="store_true", help="Use focal loss instead of CrossEntropy"
    )
    parser.add_argument("--num_leads", type=int, default=1, help="Number of ECG leads")

    args = parser.parse_args()

    train_multiclass_classifier_advanced(
        data_dir=args.data_dir,
        model_save_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_focal_loss=args.focal_loss,
        num_leads=args.num_leads,
    )
