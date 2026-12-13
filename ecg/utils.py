"""
Web Visualization & File Parsing Utilities for Django ECG App.

Renders Matplotlib figures (ECG Waveform, FFT Magnitude Spectrum, SHAP Explanations)
saved to media/ecg_uploads/ for rendering inside Django HTML result templates.
"""

from pathlib import Path
from typing import Tuple, List, Optional
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Django server thread safety
import matplotlib.pyplot as plt
import numpy as np


def parse_uploaded_ecg_file(file_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Parses an uploaded ECG file (.csv, .txt, .dat) into a 1D numpy signal array.

    Returns:
    --------
    - signal_data : 1D numpy float array
    - r_peaks : Optional 1D numpy int array if peak indices are present
    """
    file_path = Path(file_path)
    ext = file_path.suffix.lower()

    if ext in [".csv", ".txt"]:
        try:
            # Try parsing line by line or delimiter separated
            data = np.loadtxt(file_path, delimiter=",")
        except Exception:
            try:
                data = np.loadtxt(file_path)
            except Exception as e:
                raise ValueError(f"Could not parse numeric ECG values from {file_path.name}: {e}")

        if data.ndim == 1:
            return data.astype(np.float32), None
        elif data.ndim == 2:
            # Take first column as ECG signal
            return data[:, 0].astype(np.float32), None
        else:
            raise ValueError(f"Invalid signal shape in uploaded file: {data.shape}")

    elif ext == ".dat":
        # WFDB record reader
        import wfdb
        record_base = str(file_path.with_suffix(""))
        record = wfdb.rdrecord(record_base)
        signal_data = record.p_signal[:, 0]
        try:
            annotation = wfdb.rdann(record_base, "atr")
            r_peaks = annotation.sample
        except Exception:
            r_peaks = None
        return signal_data.astype(np.float32), r_peaks
    else:
        raise ValueError(f"Unsupported file format: {ext}")


def generate_waveform_plot(
    raw_signal: np.ndarray,
    preprocessed_signal: np.ndarray,
    output_path: Path,
    title: str = "ECG Waveform Analysis"
) -> str:
    """Renders Raw vs Preprocessed ECG Waveform plot and saves to media directory."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), dpi=200)

    t1 = np.arange(len(raw_signal[:1800])) / 360.0
    ax1.plot(t1, raw_signal[:1800], color="#d62728", linewidth=1.2, alpha=0.85)
    ax1.set_title("Raw Uploaded ECG Signal", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Amplitude", fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.5)

    t2 = np.arange(len(preprocessed_signal[:1800])) / 360.0
    ax2.plot(t2, preprocessed_signal[:1800], color="#1f77b4", linewidth=1.2)
    ax2.set_title("Preprocessed & Filtered ECG Waveform (0.5 - 45 Hz SOS Bandpass)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time (seconds)", fontsize=10)
    ax2.set_ylabel("Normalized Amplitude", fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    return output_path.name


def generate_fft_plot(
    fft_features: np.ndarray,
    output_path: Path,
    title: str = "FFT Frequency Spectrum"
) -> str:
    """Renders FFT Spectrum magnitude bar chart figure."""
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=200)

    bins = np.arange(len(fft_features))
    ax.bar(bins, fft_features, color="#2ca02c", edgecolor="black", linewidth=0.5, alpha=0.85)

    ax.set_title("FFT Positive Frequency Magnitude Spectrum Features", fontsize=11, fontweight="bold")
    ax.set_xlabel("Frequency Bin Index", fontsize=10)
    ax.set_ylabel("Scaled Spectrum Magnitude", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    return output_path.name


def generate_shap_attribution_plot(
    ecg_beat: np.ndarray,
    shap_time_scores: np.ndarray,
    predicted_class: str,
    confidence: float,
    output_path: Path
) -> str:
    """Renders SHAP attribution color-coded heatmap overlay on ECG waveform."""
    fig, ax = plt.subplots(figsize=(9, 4), dpi=200)

    timesteps = np.arange(len(ecg_beat))
    max_shap = np.max(np.abs(shap_time_scores)) + 1e-9
    norm_shap = shap_time_scores / max_shap

    ax.plot(timesteps, ecg_beat, color="#333333", linewidth=1.5, alpha=0.75, label="ECG Beat")

    scatter = ax.scatter(
        timesteps,
        ecg_beat,
        c=norm_shap,
        cmap="coolwarm",
        s=30,
        zorder=4,
        vmin=-1,
        vmax=1
    )

    cbar = fig.colorbar(scatter, ax=ax, orientation="vertical", pad=0.02)
    cbar.set_label("SHAP Feature Attribution Score", fontsize=9)

    ax.set_title(
        f"SHAP Explainability Attribution Overlay\n"
        f"Predicted Arrhythmia: {predicted_class} (Confidence: {confidence*100:.2f}%)",
        fontsize=11,
        fontweight="bold"
    )
    ax.set_xlabel("Sample Index (Timesteps)", fontsize=10)
    ax.set_ylabel("Normalized Amplitude", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    return output_path.name
