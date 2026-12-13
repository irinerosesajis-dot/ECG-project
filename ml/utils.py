"""
Utility Functions for Logging, Reproducibility, Artifact Persistence, and Plotting in ML Package.
"""

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf


def setup_logger(name: str = "ECG_ML", level: int = logging.INFO) -> logging.Logger:
    """Configures and returns a formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def set_seed(seed: int = 42) -> None:
    """
    Sets random seed across Python random, NumPy, and TensorFlow
    to ensure full experimental reproducibility.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def save_json(data: Dict[str, Any], filepath: Path) -> None:
    """Saves a dictionary to a JSON file cleanly."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def load_json(filepath: Path) -> Dict[str, Any]:
    """Loads a JSON file as a dictionary."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def save_scaler(scaler: Any, filepath: Path) -> None:
    """Saves a fitted scikit-learn scaler artifact using joblib."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, filepath)


def load_scaler(filepath: Path) -> Any:
    """Loads a persisted scikit-learn scaler artifact."""
    if not Path(filepath).exists():
        raise FileNotFoundError(f"Scaler artifact not found at {filepath}")
    return joblib.load(filepath)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Path,
    title: str = "Arrhythmia Classification Confusion Matrix"
) -> None:
    """Generates and saves an annotated confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar=True
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Class", fontsize=12, labelpad=10)
    ax.set_ylabel("True Class", fontsize=12, labelpad=10)
    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Path,
    title_prefix: str = "BiLSTM + FFT Model"
) -> None:
    """Plots and saves training vs validation accuracy and loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    epochs = range(1, len(history["accuracy"]) + 1)

    ax1.plot(epochs, history["accuracy"], "o-", label="Training Accuracy", color="#1f77b4", linewidth=2)
    if "val_accuracy" in history:
        ax1.plot(epochs, history["val_accuracy"], "s-", label="Validation Accuracy", color="#ff7f0e", linewidth=2)
    ax1.set_title(f"{title_prefix} - Accuracy Curve", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Accuracy", fontsize=11)
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.plot(epochs, history["loss"], "o-", label="Training Loss", color="#1f77b4", linewidth=2)
    if "val_loss" in history:
        ax2.plot(epochs, history["val_loss"], "s-", label="Validation Loss", color="#ff7f0e", linewidth=2)
    ax2.set_title(f"{title_prefix} - Loss Curve", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Loss", fontsize=11)
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_per_class_f1(
    class_names: List[str],
    f1_scores: List[float],
    save_path: Path
) -> None:
    """Plots and saves per-class F1 performance bar chart."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    bars = ax.bar(class_names, f1_scores, color="#2ca02c", edgecolor="black", alpha=0.85)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold"
        )

    ax.set_title("Per-Class F1-Score Breakdown", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Arrhythmia Class", fontsize=11)
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
