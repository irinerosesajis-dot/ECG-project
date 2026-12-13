"""
FFT Frequency-Domain Feature Extraction Module.

Extracts magnitude spectrum features from heartbeat waveforms using Real Fast Fourier
Transform (rfft), retains positive frequency components, normalizes energy,
and resamples/truncates to target FFT feature dimension.
"""

from typing import Union
import numpy as np

from ml.config import FFT_SIZE


def extract_single_fft(
    ecg_segment: np.ndarray,
    fft_size: int = FFT_SIZE
) -> np.ndarray:
    """Extracts positive frequency FFT magnitude spectrum features from a single beat."""
    segment_len = len(ecg_segment)
    if segment_len == 0:
        return np.zeros(fft_size, dtype=np.float32)

    windowed_segment = ecg_segment * np.hanning(segment_len)
    fft_complex = np.fft.rfft(windowed_segment)
    fft_magnitude = np.abs(fft_complex) / float(segment_len)

    num_positive_components = len(fft_magnitude)

    if num_positive_components == fft_size:
        fft_features = fft_magnitude
    elif num_positive_components > fft_size:
        fft_features = fft_magnitude[:fft_size]
    else:
        x_old = np.linspace(0, 1, num_positive_components)
        x_new = np.linspace(0, 1, fft_size)
        fft_features = np.interp(x_new, x_old, fft_magnitude)

    return fft_features.astype(np.float32)


def extract_fft_features(
    ecg_segments: np.ndarray,
    fft_size: int = FFT_SIZE
) -> np.ndarray:
    """Batch extraction of FFT frequency-domain features for single or multiple heartbeat segments."""
    if ecg_segments.ndim == 1:
        features = extract_single_fft(ecg_segments, fft_size=fft_size)
        return features.reshape(1, -1)

    elif ecg_segments.ndim == 2:
        num_samples = ecg_segments.shape[0]
        fft_matrix = np.zeros((num_samples, fft_size), dtype=np.float32)

        for i in range(num_samples):
            fft_matrix[i] = extract_single_fft(ecg_segments[i], fft_size=fft_size)

        return fft_matrix
    else:
        raise ValueError(f"Invalid input array dimension for FFT extraction: {ecg_segments.ndim}")
