"""
Feature Fusion Module

Implements multimodal feature fusion for wearable stress detection by
combining HRV and EDA features into a unified representation.

Supports:
- Simple concatenation (baseline)
- Attention-based weighting (advanced option)
"""

import numpy as np
from typing import Dict


def normalize_features(features: np.ndarray) -> np.ndarray:
    """
    Z-score normalization for fused features.
    """
    mean = np.mean(features, axis=0, keepdims=True)
    std = np.std(features, axis=0, keepdims=True) + 1e-6
    return (features - mean) / std


# ---------------------------------------------------------
# Fusion Strategies
# ---------------------------------------------------------

def concatenate_features(
    hrv_features: Dict[str, float],
    eda_features: Dict[str, float]
) -> np.ndarray:
    """
    Concatenates HRV and EDA features.

    Args:
        hrv_features (dict): HRV feature dictionary
        eda_features (dict): EDA feature dictionary

    Returns:
        np.ndarray: Fused feature vector
    """
    hrv_vector = np.array(list(hrv_features.values()), dtype=np.float32)
    eda_vector = np.array(list(eda_features.values()), dtype=np.float32)

    return np.concatenate([hrv_vector, eda_vector])


def attention_fusion(
    hrv_features: Dict[str, float],
    eda_features: Dict[str, float]
) -> np.ndarray:
    """
    Simple attention-style fusion by weighting modalities
    based on relative feature magnitudes.

    This is a lightweight approximation suitable for
    wearable-scale pipelines.
    """
    hrv_vector = np.array(list(hrv_features.values()), dtype=np.float32)
    eda_vector = np.array(list(eda_features.values()), dtype=np.float32)

    # Compute modality-level attention weights
    hrv_score = np.mean(np.abs(hrv_vector))
    eda_score = np.mean(np.abs(eda_vector))

    total = hrv_score + eda_score + 1e-6
    hrv_weight = hrv_score / total
    eda_weight = eda_score / total

    fused = np.concatenate([
        hrv_weight * hrv_vector,
        eda_weight * eda_vector
    ])

    return fused


# ---------------------------------------------------------
# Unified Fusion Interface
# ---------------------------------------------------------

def fuse_features(
    hrv_features: Dict[str, float],
    eda_features: Dict[str, float],
    method: str = "concatenate",
    normalize: bool = True
) -> np.ndarray:
    """
    Fuses HRV and EDA features using the specified method.

    Args:
        hrv_features (dict): HRV feature dictionary
        eda_features (dict): EDA feature dictionary
        method (str): "concatenate" or "attention"
        normalize (bool): Whether to normalize fused features

    Returns:
        np.ndarray: Final fused feature vector
    """

    if method == "concatenate":
        fused = concatenate_features(hrv_features, eda_features)
    elif method == "attention":
        fused = attention_fusion(hrv_features, eda_features)
    else:
        raise ValueError(f"Unknown fusion method: {method}")

    if normalize:
        fused = normalize_features(fused)

    return fused
