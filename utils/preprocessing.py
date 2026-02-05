
import numpy as np
from typing import Tuple, List


# ---------------------------------------------------------
# Sliding Window Utilities
# ---------------------------------------------------------

def sliding_window(
    signal: np.ndarray,
    window_size: int,
    stride: int
) -> List[np.ndarray]:
    """
    Splits a 1D or 2D signal into overlapping sliding windows.

    Args:
        signal (np.ndarray): Signal array (T,) or (T, F)
        window_size (int): Window length (samples)
        stride (int): Step size between windows

    Returns:
        List[np.ndarray]: List of windowed segments
    """
    windows = []
    start = 0

    while start + window_size <= len(signal):
        windows.append(signal[start:start + window_size])
        start += stride

    return windows


# ---------------------------------------------------------
# Temporal Alignment
# ---------------------------------------------------------

def align_modalities(
    hrv_features: np.ndarray,
    eda_features: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aligns HRV and EDA feature sequences in time.

    This is useful when feature extraction pipelines
    produce different sequence lengths.

    Args:
        hrv_features (np.ndarray): (T1, F1)
        eda_features (np.ndarray): (T2, F2)

    Returns:
        Tuple[np.ndarray, np.ndarray]: Time-aligned features
    """
    min_len = min(len(hrv_features), len(eda_features))

    return (
        hrv_features[:min_len],
        eda_features[:min_len]
    )


# ---------------------------------------------------------
# Sequence Construction
# ---------------------------------------------------------

def build_feature_sequences(
    fused_features: np.ndarray,
    labels: np.ndarray,
    sequence_length: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds temporal sequences for LSTM input.

    Args:
        fused_features (np.ndarray): (N, F)
        labels (np.ndarray): (N,)
        sequence_length (int): Number of timesteps per sequence

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            X -> (M, sequence_length, F)
            y -> (M,)
    """
    X, y = [], []

    for i in range(len(fused_features) - sequence_length):
        X.append(fused_features[i:i + sequence_length])
        y.append(labels[i + sequence_length])

    return np.array(X), np.array(y)


# ---------------------------------------------------------
# Normalization
# ---------------------------------------------------------

def normalize_features(
    features: np.ndarray
) -> np.ndarray:
    """
    Z-score normalization across feature dimensions.

    Args:
        features (np.ndarray): (N, F)

    Returns:
        np.ndarray: Normalized features
    """
    mean = np.mean(features, axis=0, keepdims=True)
    std = np.std(features, axis=0, keepdims=True) + 1e-6
    return (features - mean) / std