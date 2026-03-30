import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred_binary = (y_pred >= threshold).astype(int)
    y_true = np.asarray(y_true, dtype=int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred_binary),
        "precision": precision_score(y_true, y_pred_binary, zero_division=0),
        "recall": recall_score(y_true, y_pred_binary, zero_division=0),
        "f1": f1_score(y_true, y_pred_binary, zero_division=0),
    }

    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_pred)
    except:
        metrics["roc_auc"] = 0.0

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred_binary).tolist()

    return metrics


def calculate_multiclass_metrics(y_true: np.ndarray, y_pred_probs: np.ndarray) -> dict:
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.asarray(y_true, dtype=int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

    try:
        roc_auc = roc_auc_score(y_true, y_pred_probs, multi_class="ovr", zero_division=0)
        metrics["roc_auc"] = roc_auc
    except:
        metrics["roc_auc"] = 0.0

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    metrics["per_class_report"] = classification_report(y_true, y_pred, output_dict=True)

    return metrics


def calculate_class_weights(y: np.ndarray, num_classes: int) -> dict:
    """Calculate class weights for imbalanced datasets"""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    weights = {}

    for i in range(num_classes):
        if i in unique:
            weights[i] = total / (num_classes * counts[list(unique).index(i)])
        else:
            weights[i] = 1.0

    return weights
