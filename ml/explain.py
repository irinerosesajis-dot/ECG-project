"""
SHAP Explainable AI Module for Dual-Input BiLSTM + FFT Model.

Computes SHAP attribution scores for multi-input Keras models [X_time, X_fft],
explaining both time-domain ECG morphological features and frequency-domain FFT spectral components
for predicted arrhythmia classes. Generates figures saved to results/shap/.
"""

from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import matplotlib.pyplot as plt
import numpy as np
import shap
import tensorflow as tf

from ml.config import (
    DATASET_PATH,
    MODEL_PATH,
    TIME_SCALER_PATH,
    FFT_SCALER_PATH,
    RR_SCALER_PATH,
    TEST_RECORDS,
    CLASS_NAMES,
    SHAP_DIR,
    NUM_SHAP_SAMPLES,
    TARGET_LENGTH,
    FFT_SIZE,
    RR_FEATURE_SIZE
)
from ml.dataset import MITBIHDataset
from ml.utils import setup_logger, load_scaler

logger = setup_logger("SHAP_Explainer")


class ECGDualSHAPExplainer:
    """SHAP Explainer for tri-input [Time-Domain ECG, FFT Features, RR-Interval Features] Keras models."""

    def __init__(
        self,
        model: tf.keras.Model,
        background_time: np.ndarray,
        background_fft: np.ndarray,
        background_rr: np.ndarray
    ):
        self.model = model
        self.background_time = background_time
        self.background_fft = background_fft
        self.background_rr = background_rr
        self.explainer = None
        self.explainer_type = None

        self._init_explainer()

    def _init_explainer(self) -> None:
        background = [self.background_time, self.background_fft, self.background_rr]

        try:
            logger.info("Attempting to initialize shap.GradientExplainer...")
            self.explainer = shap.GradientExplainer(self.model, background)
            self.explainer_type = "GradientExplainer"
            logger.info("Successfully initialized shap.GradientExplainer.")
            return
        except Exception as e:
            logger.warning(f"GradientExplainer initialization failed: {e}")

        try:
            logger.info("Attempting to initialize shap.DeepExplainer...")
            self.explainer = shap.DeepExplainer(self.model, background)
            self.explainer_type = "DeepExplainer"
            logger.info("Successfully initialized shap.DeepExplainer.")
            return
        except Exception as e:
            logger.warning(f"DeepExplainer initialization failed: {e}")

        try:
            logger.info("Attempting to initialize shap.KernelExplainer fallback...")

            def predict_concat(concatenated_inputs: np.ndarray) -> np.ndarray:
                time_flat = concatenated_inputs[:, :TARGET_LENGTH]
                fft = concatenated_inputs[:, TARGET_LENGTH:TARGET_LENGTH + FFT_SIZE]
                rr = concatenated_inputs[:, TARGET_LENGTH + FFT_SIZE:]
                time = time_flat.reshape(-1, TARGET_LENGTH, 1)
                return self.model.predict([time, fft, rr], batch_size=32, verbose=0)

            bg_concat = np.hstack([
                self.background_time.reshape(len(self.background_time), -1),
                self.background_fft,
                self.background_rr
            ])
            self.explainer = shap.KernelExplainer(predict_concat, bg_concat[:20])
            self.explainer_type = "KernelExplainer"
            logger.info("Successfully initialized shap.KernelExplainer fallback.")
        except Exception as e:
            logger.error(f"Failed to initialize any SHAP explainer: {e}")
            raise RuntimeError("SHAP explainer initialization failed. Verify SHAP and TF versions.")

    def compute_shap_values(
        self,
        samples_time: np.ndarray,
        samples_fft: np.ndarray,
        samples_rr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        test_inputs = [samples_time, samples_fft, samples_rr]

        if self.explainer_type in ["GradientExplainer", "DeepExplainer"]:
            shap_vals = self.explainer.shap_values(test_inputs)
            if isinstance(shap_vals, list) and len(shap_vals) == 3:
                shap_time, shap_fft, shap_rr = shap_vals[0], shap_vals[1], shap_vals[2]
            elif isinstance(shap_vals, list) and len(shap_vals) == len(CLASS_NAMES):
                shap_time = np.array([class_vals[0] for class_vals in shap_vals])
                shap_fft = np.array([class_vals[1] for class_vals in shap_vals])
                shap_rr = np.array([class_vals[2] for class_vals in shap_vals])
            else:
                shap_time, shap_fft, shap_rr = shap_vals[0], shap_vals[1], shap_vals[2]

            return np.array(shap_time), np.array(shap_fft), np.array(shap_rr)

        elif self.explainer_type == "KernelExplainer":
            concat_samples = np.hstack([
                samples_time.reshape(len(samples_time), -1),
                samples_fft,
                samples_rr
            ])
            shap_concat = self.explainer.shap_values(concat_samples, nsamples=100)
            if isinstance(shap_concat, list):
                shap_concat = np.array(shap_concat)

            shap_time = shap_concat[:, :, :TARGET_LENGTH]
            shap_fft = shap_concat[:, :, TARGET_LENGTH:TARGET_LENGTH + FFT_SIZE]
            shap_rr = shap_concat[:, :, TARGET_LENGTH + FFT_SIZE:]
            return shap_time, shap_fft, shap_rr

        else:
            raise RuntimeError("Explainer type not configured.")


def visualize_and_save_shap(
    sample_idx: int,
    raw_time_signal: np.ndarray,
    scaled_fft_signal: np.ndarray,
    shap_time_sample: np.ndarray,
    shap_fft_sample: np.ndarray,
    true_class: str,
    pred_class: str,
    confidence: float,
    save_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), dpi=300)

    time_indices = np.arange(len(raw_time_signal))
    max_abs_shap_time = np.max(np.abs(shap_time_sample)) + 1e-9
    norm_shap_time = shap_time_sample / max_abs_shap_time

    ax1.plot(time_indices, raw_time_signal, color="#333333", linewidth=1.5, label="ECG Waveform", alpha=0.7)

    scatter = ax1.scatter(
        time_indices,
        raw_time_signal,
        c=norm_shap_time,
        cmap="coolwarm",
        s=25,
        zorder=3,
        vmin=-1,
        vmax=1
    )
    cbar1 = fig.colorbar(scatter, ax=ax1, orientation="vertical", pad=0.02)
    cbar1.set_label("Relative SHAP Attribution", fontsize=9)

    ax1.set_title(
        f"Sample #{sample_idx} - Time-Domain ECG Feature Importance\n"
        f"True Class: {true_class} | Predicted: {pred_class} (Confidence: {confidence*100:.2f}%)",
        fontsize=12,
        fontweight="bold"
    )
    ax1.set_xlabel("Sample Index (Timesteps)", fontsize=10)
    ax1.set_ylabel("Normalized Amplitude", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)

    freq_bins = np.arange(len(scaled_fft_signal))
    max_abs_shap_fft = np.max(np.abs(shap_fft_sample)) + 1e-9
    norm_shap_fft = shap_fft_sample / max_abs_shap_fft

    colors = ["#d62728" if v > 0 else "#1f77b4" for v in norm_shap_fft]
    ax2.bar(freq_bins, scaled_fft_signal, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)

    ax2.set_title("Frequency-Domain FFT Spectrum (Red: Positive SHAP, Blue: Negative SHAP)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("FFT Positive Frequency Bin Index", fontsize=10)
    ax2.set_ylabel("Scaled Spectrum Magnitude", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def run_explainability_pipeline(num_samples: int = NUM_SHAP_SAMPLES) -> None:
    logger.info("Starting SHAP Explainability analysis...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Train model first.")

    model = tf.keras.models.load_model(str(MODEL_PATH))
    time_scaler = load_scaler(TIME_SCALER_PATH)
    fft_scaler = load_scaler(FFT_SCALER_PATH)
    rr_scaler = load_scaler(RR_SCALER_PATH)

    loader = MITBIHDataset(dataset_path=DATASET_PATH)
    X_test_time, X_test_fft, X_test_rr, y_test = loader.load_split_dataset(TEST_RECORDS, split_name="Test")

    num_test, seq_len, num_feats = X_test_time.shape
    X_test_time_sc = time_scaler.transform(X_test_time.reshape(-1, num_feats)).reshape(X_test_time.shape)
    X_test_fft_sc = fft_scaler.transform(X_test_fft)
    X_test_rr_sc = rr_scaler.transform(X_test_rr)

    from ml.config import SHAP_BG_PATH, TRAIN_RECORDS
    import joblib

    if SHAP_BG_PATH.exists():
        bg_data = joblib.load(SHAP_BG_PATH)
        bg_time = bg_data["time"]
        bg_fft = bg_data["fft"]
        bg_rr = bg_data["rr"]
    else:
        logger.info("Loading background reference dataset strictly from TRAINING records...")
        X_tr_time, X_tr_fft, X_tr_rr, _ = loader.load_split_dataset(TRAIN_RECORDS, split_name="Train_SHAP")
        num_tr, seq_len, num_feats = X_tr_time.shape
        X_tr_time_sc = time_scaler.transform(X_tr_time.reshape(-1, num_feats)).reshape(X_tr_time.shape)
        X_tr_fft_sc = fft_scaler.transform(X_tr_fft)
        X_tr_rr_sc = rr_scaler.transform(X_tr_rr)
        bg_indices = np.random.choice(len(X_tr_time_sc), size=min(50, len(X_tr_time_sc)), replace=False)
        bg_time = X_tr_time_sc[bg_indices]
        bg_fft = X_tr_fft_sc[bg_indices]
        bg_rr = X_tr_rr_sc[bg_indices]

    target_count = min(num_samples, len(X_test_time))
    sample_indices = np.random.choice(len(X_test_time), size=target_count, replace=False)

    exp_time_samples = X_test_time_sc[sample_indices]
    exp_fft_samples = X_test_fft_sc[sample_indices]
    exp_rr_samples = X_test_rr_sc[sample_indices]
    exp_y_true = y_test[sample_indices]

    preds_probs = model.predict([exp_time_samples, exp_fft_samples, exp_rr_samples], verbose=0)
    preds_class_idx = np.argmax(preds_probs, axis=1)

    dualesh_explainer = ECGDualSHAPExplainer(model, bg_time, bg_fft, bg_rr)
    shap_time_all, shap_fft_all, shap_rr_all = dualesh_explainer.compute_shap_values(
        exp_time_samples, exp_fft_samples, exp_rr_samples
    )

    logger.info(f"Generating SHAP explanation figures for {target_count} samples...")
    for i in range(target_count):
        true_cls_name = CLASS_NAMES[exp_y_true[i]]
        pred_cls_idx = preds_class_idx[i]
        pred_cls_name = CLASS_NAMES[pred_cls_idx]
        conf = float(preds_probs[i, pred_cls_idx])

        # shap.GradientExplainer, for this single softmax-output model, returns
        # per-input arrays shaped (batch, *feature_dims, num_classes) -- the
        # class dimension is the LAST axis, not a leading per-class list.
        if shap_time_all.shape[-1] == len(CLASS_NAMES):
            st = shap_time_all[i, ..., pred_cls_idx].flatten()
            sf = shap_fft_all[i, ..., pred_cls_idx].flatten()
        elif shap_time_all.ndim == 4 and shap_time_all.shape[0] == len(CLASS_NAMES):
            st = shap_time_all[pred_cls_idx, i].flatten()
            sf = shap_fft_all[pred_cls_idx, i].flatten()
        elif shap_time_all.ndim == 3 and shap_time_all.shape[0] == target_count:
            st = shap_time_all[i].flatten()
            sf = shap_fft_all[i].flatten()
        else:
            st = shap_time_all[i].flatten() if shap_time_all.ndim >= 2 else shap_time_all.flatten()
            sf = shap_fft_all[i].flatten() if shap_fft_all.ndim >= 2 else shap_fft_all.flatten()

        raw_waveform = X_test_time[sample_indices[i]].flatten()
        scaled_fft = exp_fft_samples[i].flatten()

        save_fig_path = SHAP_DIR / f"shap_sample_{i+1}_pred_{pred_cls_name}.png"
        visualize_and_save_shap(
            sample_idx=i+1,
            raw_time_signal=raw_waveform,
            scaled_fft_signal=scaled_fft,
            shap_time_sample=st,
            shap_fft_sample=sf,
            true_class=true_cls_name,
            pred_class=pred_cls_name,
            confidence=conf,
            save_path=save_fig_path
        )
        logger.info(f"Saved SHAP explanation figure to {save_fig_path}")

    logger.info("SHAP Explainability execution completed.")


def explain_single_sample(
    model: tf.keras.Model,
    scaled_time_sample: np.ndarray,
    scaled_fft_sample: np.ndarray,
    target_class_idx: int,
    scaled_rr_sample: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes genuine SHAP attribution values for a single beat sample specifically
    explaining why the model predicted target_class_idx.

    SHAP background reference data is loaded exclusively from SHAP_BG_PATH
    (which is constructed strictly from the training dataset).
    Raises FileNotFoundError if background reference artifacts are missing.
    """
    from ml.config import SHAP_BG_PATH
    import joblib

    if not SHAP_BG_PATH.exists():
        raise FileNotFoundError(
            f"SHAP background reference dataset not found at {SHAP_BG_PATH}. "
            "Please train the model using 'python -m ml.train' to generate training-only background reference data."
        )

    shap_bg_data = joblib.load(SHAP_BG_PATH)
    bg_time = shap_bg_data["time"]
    bg_fft = shap_bg_data["fft"]
    bg_rr = shap_bg_data["rr"]

    # Ensure inputs have 3D (1, 270, 1), 2D (1, 64), and 2D (1, RR_FEATURE_SIZE) batch shapes
    if scaled_time_sample.ndim == 2:
        scaled_time_sample = np.expand_dims(scaled_time_sample, axis=0)
    if scaled_fft_sample.ndim == 1:
        scaled_fft_sample = np.expand_dims(scaled_fft_sample, axis=0)
    if scaled_rr_sample is None:
        # No neighboring-beat context available for this sample -- fall back to
        # a neutral (average, non-premature) RR feature vector, scaled the
        # same way the training data was.
        from ml.rr_features import compute_single_beat_rr_fallback
        rr_scaler = load_scaler(RR_SCALER_PATH)
        scaled_rr_sample = rr_scaler.transform(compute_single_beat_rr_fallback())
    elif scaled_rr_sample.ndim == 1:
        scaled_rr_sample = np.expand_dims(scaled_rr_sample, axis=0)

    explainer = ECGDualSHAPExplainer(model, bg_time, bg_fft, bg_rr)
    shap_time_all, shap_fft_all, shap_rr_all = explainer.compute_shap_values(
        scaled_time_sample, scaled_fft_sample, scaled_rr_sample
    )

    # Extract attribution specifically for predicted target_class_idx.
    # shap.GradientExplainer, for this single softmax-output model, returns
    # per-input arrays shaped (batch, *feature_dims, num_classes) -- the
    # class dimension is the LAST axis, not a leading per-class list.
    if shap_time_all.shape[-1] == len(CLASS_NAMES):
        st = shap_time_all[0, ..., target_class_idx].flatten()
        sf = shap_fft_all[0, ..., target_class_idx].flatten()
    elif shap_time_all.ndim == 4 and shap_time_all.shape[0] == len(CLASS_NAMES):
        st = shap_time_all[target_class_idx, 0].flatten()
        sf = shap_fft_all[target_class_idx, 0].flatten()
    elif shap_time_all.ndim == 3 and shap_time_all.shape[0] == len(CLASS_NAMES):
        st = shap_time_all[target_class_idx].flatten()
        sf = shap_fft_all[target_class_idx].flatten()
    else:
        st = shap_time_all[0].flatten() if shap_time_all.ndim >= 2 else shap_time_all.flatten()
        sf = shap_fft_all[0].flatten() if shap_fft_all.ndim >= 2 else shap_fft_all.flatten()

    return st, sf


if __name__ == "__main__":
    run_explainability_pipeline()

