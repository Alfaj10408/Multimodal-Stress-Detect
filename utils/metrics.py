"""
Evaluation Metrics for Multi-Modal Stress Detection

Implements standard metrics used in wearable and digital health
applications for stress classification and regression tasks.
"""

import numpy as np
import torch
from typing import Dict, Optional

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error
)


# ---------------------------------------------------------
# Classification Metrics
# ---------------------------------------------------------

def classification_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: Optional[int] = None
) -> Dict[str, float]:
    """
    Computes metrics for stress classification.

    Args:
        preds (Tensor): Predicted class indices (N,)
        targets (Tensor): Ground truth labels (N,)
        num_classes (int, optional): Number of classes (for AUROC)

    Returns:
        Dict[str, float]: Classification metrics
    """

    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()

    metrics = {
        "accuracy": accuracy_score(targets_np, preds_np),
        "f1_macro": f1_score(targets_np, preds_np, average="macro"),
        "f1_weighted": f1_score(targets_np, preds_np, average="weighted"),
    }

    # AUROC (multi-class, optional)
    if num_classes is not None and num_classes > 2:
        try:
            targets_onehot = np.eye(num_classes)[targets_np]
            preds_onehot = np.eye(num_classes)[preds_np]

            metrics["auroc"] = roc_auc_score(
                targets_onehot,
                preds_onehot,
                average="macro",
                multi_class="ovr"
            )
        except ValueError:
            metrics["auroc"] = float("nan")

    return metrics


# ---------------------------------------------------------
# Regression Metrics
# ---------------------------------------------------------

def regression_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor
) -> Dict[str, float]:
    """
    Computes metrics for continuous stress regression.

    Args:
        preds (Tensor): Predicted stress scores (N,)
        targets (Tensor): Ground truth stress scores (N,)

    Returns:
        Dict[str, float]: Regression metrics
    """

    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()

    metrics = {
        "mse": mean_squared_error(targets_np, preds_np),
        "rmse": np.sqrt(mean_squared_error(targets_np, preds_np)),
        "mae": mean_absolute_error(targets_np, preds_np),
    }

    return metrics


# ---------------------------------------------------------
# Unified Interface
# ---------------------------------------------------------

def compute_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    task: str = "classification",
    num_classes: Optional[int] = None
) -> Dict[str, float]:
    """
    Unified metric computation interface.

    Args:
        preds (Tensor): Predictions
        targets (Tensor): Ground truth labels
        task (str): "classification" or "regression"
        num_classes (int, optional): Number of classes

    Returns:
        Dict[str, float]: Evaluation metrics
    """

    if task == "classification":
        return classification_metrics(
            preds,
            targets,
            num_classes=num_classes
        )

    elif task == "regression":
        return regression_metrics(preds, targets)

    else:
        raise ValueError(f"Unsupported task type: {task}")
