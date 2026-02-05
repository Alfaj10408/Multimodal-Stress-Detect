"""
HRV Feature Extraction

Implements time-domain and frequency-domain Heart Rate Variability (HRV)
features commonly used for stress quantification and digital biomarker
development from wearable devices.

Input is assumed to be a sequence of RR intervals (in milliseconds).
"""

import numpy as np
from scipy.signal import welch
from typing import Dict


# ---------------------------------------------------------
# Time-Domain HRV Features
# ---------------------------------------------------------

def time_domain_features(rr_intervals: np.ndarray) -> Dict[str, float]:
    """
    Computes time-domain HRV features.

    Args:
        rr_intervals (np.ndarray): RR intervals in milliseconds

    Returns:
        Dict[str, float]: Time-domain HRV features
    """

    rr = np.asarray(rr_intervals)

    diff_rr = np.diff(rr)

    features = {
        "mean_rr": np.mean(rr),
        "sdnn": np.std(rr, ddof=1),
        "rmssd": np.sqrt(np.mean(diff_rr ** 2)),
        "pnn50": np.sum(np.abs(diff_rr) > 50) / len(diff_rr)
    }

    return features


# ---------------------------------------------------------
# Frequency-Domain HRV Features
# ---------------------------------------------------------

def frequency_domain_features(
    rr_intervals: np.ndarray,
    sampling_rate: float = 4.0
) -> Dict[str, float]:
    """
    Computes frequency-domain HRV features using Welch PSD.

    Args:
        rr_intervals (np.ndarray): RR intervals in milliseconds
        sampling_rate (float): Resampled RR frequency (Hz)

    Returns:
        Dict[str, float]: Frequency-domain HRV features
    """

    # Convert RR intervals to seconds
    rr_sec = rr_intervals / 1000.0

    # Remove mean
    rr_sec = rr_sec - np.mean(rr_sec)

    # Power spectral density
    freqs, psd = welch(
        rr_sec,
        fs=sampling_rate,
        nperseg=min(256, len(rr_sec))
    )

    # Frequency bands (Hz)
    lf_band = (0.04, 0.15)
    hf_band = (0.15, 0.40)

    lf_power = np.trapz(
        psd[(freqs >= lf_band[0]) & (freqs < lf_band[1])],
        freqs[(freqs >= lf_band[0]) & (freqs < lf_band[1])]
    )

    hf_power = np.trapz(
        psd[(freqs >= hf_band[0]) & (freqs < hf_band[1])],
        freqs[(freqs >= hf_band[0]) & (freqs < hf_band[1])]
    )

    features = {
        "lf_power": lf_power,
        "hf_power": hf_power,
        "lf_hf_ratio": lf_power / (hf_power + 1e-6)
    }

    return features


# ---------------------------------------------------------
# Unified HRV Feature Extraction
# ---------------------------------------------------------

def extract_hrv_features(
    rr_intervals: np.ndarray,
    sampling_rate: float = 4.0
) -> Dict[str, float]:
    """
    Extracts both time-domain and frequency-domain HRV features.

    Args:
        rr_intervals (np.ndarray): RR intervals in milliseconds
        sampling_rate (float): Resampled RR frequency (Hz)

    Returns:
        Dict[str, float]: Combined HRV feature dictionary
    """

    features = {}
    features.update(time_domain_features(rr_intervals))
    features.update(
        frequency_domain_features(
            rr_intervals,
            sampling_rate=sampling_rate
        )
    )

    return features
