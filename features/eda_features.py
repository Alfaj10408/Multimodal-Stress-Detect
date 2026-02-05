"""
EDA Feature Extraction

Implements feature extraction for Electrodermal Activity (EDA),
capturing both tonic (slow-varying) and phasic (rapid response)
components associated with physiological stress.

Designed for wearable sensor data and digital biomarker pipelines.
"""

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import skew
from typing import Dict


# ---------------------------------------------------------
# Signal Processing Utilities
# ---------------------------------------------------------

def butter_lowpass(cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return b, a


def butter_highpass(cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="high", analog=False)
    return b, a


def lowpass_filter(signal, cutoff, fs):
    b, a = butter_lowpass(cutoff, fs)
    return filtfilt(b, a, signal)


def highpass_filter(signal, cutoff, fs):
    b, a = butter_highpass(cutoff, fs)
    return filtfilt(b, a, signal)


# ---------------------------------------------------------
# EDA Decomposition
# ---------------------------------------------------------

def decompose_eda(
    eda_signal: np.ndarray,
    sampling_rate: int
):
    """
    Decomposes EDA signal into tonic and phasic components.

    Tonic: slow baseline changes (Skin Conductance Level)
    Phasic: rapid responses (Skin Conductance Responses)

    Returns:
        tonic, phasic
    """
    tonic = lowpass_filter(
        eda_signal, cutoff=0.05, fs=sampling_rate
    )

    phasic = highpass_filter(
        eda_signal, cutoff=0.05, fs=sampling_rate
    )

    return tonic, phasic


# ---------------------------------------------------------
# Feature Extraction
# ---------------------------------------------------------

def extract_eda_features(
    eda_signal: np.ndarray,
    sampling_rate: int
) -> Dict[str, float]:
    """
    Extracts stress-related EDA features.

    Args:
        eda_signal (np.ndarray): Raw EDA signal (1D)
        sampling_rate (int): Sampling rate in Hz

    Returns:
        Dict[str, float]: Extracted EDA features
    """

    tonic, phasic = decompose_eda(eda_signal, sampling_rate)

    features = {}

    # -----------------------------
    # Tonic Features (SCL)
    # -----------------------------
    features["tonic_mean"] = np.mean(tonic)
    features["tonic_std"] = np.std(tonic)

    # -----------------------------
    # Phasic Features (SCR)
    # -----------------------------
    features["phasic_mean"] = np.mean(phasic)
    features["phasic_std"] = np.std(phasic)

    # SCR count (number of peaks)
    scr_threshold = np.std(phasic) * 1.5
    scr_peaks = np.sum(phasic > scr_threshold)
    features["scr_count"] = scr_peaks

    # -----------------------------
    # Statistical Features
    # -----------------------------
    features["eda_mean"] = np.mean(eda_signal)
    features["eda_std"] = np.std(eda_signal)
    features["eda_skewness"] = skew(eda_signal)

    return features
