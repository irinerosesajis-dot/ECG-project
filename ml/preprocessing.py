"""
ECG Signal Preprocessing Engine using NumPy and SciPy.

Implements zero-phase forward-backward Butterworth SOS bandpass filtering,
powerline interference notch filtering, baseline wander removal, NaN/Inf handling,
and amplitude normalization.
"""

from typing import Optional, Tuple
import numpy as np
from scipy import signal

from ml.config import SAMPLING_RATE, LOWCUT, HIGHCUT, FILTER_ORDER, NOTCH_FREQ, NOTCH_Q


def remove_nan_and_inf(ecg_signal: np.ndarray) -> np.ndarray:
    """Replaces NaN and Infinite values in ECG signals safely."""
    clean_signal = np.copy(ecg_signal)
    if np.isnan(clean_signal).any() or np.isinf(clean_signal).any():
        clean_signal = np.nan_to_num(clean_signal, nan=0.0, posinf=0.0, neginf=0.0)
    return clean_signal


def design_sos_bandpass(
    lowcut: float = LOWCUT,
    highcut: float = HIGHCUT,
    fs: float = SAMPLING_RATE,
    order: int = FILTER_ORDER
) -> np.ndarray:
    """Designs Butterworth bandpass filter in Second-Order Sections (SOS) format."""
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    low = max(0.001, min(low, 0.99))
    high = max(low + 0.01, min(high, 0.99))
    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    return sos


def apply_bandpass_filter(
    ecg_signal: np.ndarray,
    lowcut: float = LOWCUT,
    highcut: float = HIGHCUT,
    fs: float = SAMPLING_RATE,
    order: int = FILTER_ORDER
) -> np.ndarray:
    """Applies zero-phase forward-backward Butterworth SOS bandpass filter."""
    clean_signal = remove_nan_and_inf(ecg_signal)
    if len(clean_signal) < 15:
        return clean_signal
    sos = design_sos_bandpass(lowcut=lowcut, highcut=highcut, fs=fs, order=order)
    filtered_signal = signal.sosfiltfilt(sos, clean_signal)
    return filtered_signal


def apply_notch_filter(
    ecg_signal: np.ndarray,
    notch_freq: float = NOTCH_FREQ,
    q_factor: float = NOTCH_Q,
    fs: float = SAMPLING_RATE
) -> np.ndarray:
    """Applies an IIR notch filter to remove powerline interference (50/60 Hz)."""
    clean_signal = remove_nan_and_inf(ecg_signal)
    nyquist = 0.5 * fs
    if notch_freq >= nyquist:
        return clean_signal

    b, a = signal.iirnotch(w0=notch_freq, Q=q_factor, fs=fs)
    if len(clean_signal) < 15:
        return clean_signal
    filtered_signal = signal.filtfilt(b, a, clean_signal)
    return filtered_signal


def normalize_waveform(
    ecg_signal: np.ndarray,
    method: str = "zscore"
) -> np.ndarray:
    """Normalizes ECG amplitude (Z-Score or MinMax)."""
    clean_signal = remove_nan_and_inf(ecg_signal)
    if method == "zscore":
        std = np.std(clean_signal)
        if std < 1e-8:
            return clean_signal - np.mean(clean_signal)
        return (clean_signal - np.mean(clean_signal)) / std
    elif method == "minmax":
        min_val = np.min(clean_signal)
        max_val = np.max(clean_signal)
        if max_val - min_val < 1e-8:
            return np.zeros_like(clean_signal)
        return 2.0 * (clean_signal - min_val) / (max_val - min_val) - 1.0
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def preprocess_ecg_signal(
    raw_signal: np.ndarray,
    sampling_rate: float = SAMPLING_RATE,
    lowcut: float = LOWCUT,
    highcut: float = HIGHCUT,
    order: int = FILTER_ORDER,
    notch_freq: float = NOTCH_FREQ,
    normalize: bool = True
) -> np.ndarray:
    """Complete end-to-end ECG signal preprocessing pipeline."""
    signal_clean = remove_nan_and_inf(raw_signal)
    signal_filtered = apply_bandpass_filter(
        signal_clean, lowcut=lowcut, highcut=highcut, fs=sampling_rate, order=order
    )
    signal_notched = apply_notch_filter(
        signal_filtered, notch_freq=notch_freq, fs=sampling_rate
    )
    if normalize:
        processed_signal = normalize_waveform(signal_notched, method="zscore")
    else:
        processed_signal = signal_notched

    return processed_signal
