"""
Training Pipeline for BiLSTM + FFT Arrhythmia Classifier.

Implements data loading, record-wise patient-independent splitting, train-only scaler fitting,
class weight calculation, dual-input model compilation, callback orchestration, model training,
and artifact persistence.
"""

from pathlib import Path
from typing import Dict, Tuple, Any
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import callbacks

from ml.config import (
    DATASET_PATH,
    MODEL_PATH,
    TIME_SCALER_PATH,
    FFT_SCALER_PATH,
    RR_SCALER_PATH,
    CONFIG_SAVE_PATH,
    LABEL_MAPPING_PATH,
    PLOTS_DIR,
    METRICS_DIR,
    RANDOM_SEED,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    CLASS_MAPPING,
    TARGET_LENGTH,
    FFT_SIZE,
    RR_FEATURE_SIZE,
    NUM_CLASSES,
    MAX_CLASS_WEIGHT,
    CLASS_WEIGHT_OVERRIDES,
    get_config_dict
)
from ml.dataset import load_mitbih_splits
from ml.model import build_bilstm_fft_model
from ml.utils import (
    setup_logger,
    set_seed,
    save_json,
    save_scaler,
    plot_training_history
)

logger = setup_logger("TrainPipeline")


def fit_and_transform_scalers(
    X_train_time: np.ndarray,
    X_val_time: np.ndarray,
    X_test_time: np.ndarray,
    X_train_fft: np.ndarray,
    X_val_fft: np.ndarray,
    X_test_fft: np.ndarray,
    X_train_rr: np.ndarray,
    X_val_rr: np.ndarray,
    X_test_rr: np.ndarray
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    StandardScaler, StandardScaler, StandardScaler
]:
    """Fits StandardScaler strictly on training samples and applies transformation."""
    logger.info("Fitting Scalers strictly on TRAINING split...")

    num_train, seq_len, num_feats = X_train_time.shape
    time_scaler = StandardScaler()

    X_train_time_2d = X_train_time.reshape(-1, num_feats)
    time_scaler.fit(X_train_time_2d)

    X_train_time_scaled = time_scaler.transform(X_train_time_2d).reshape(X_train_time.shape)
    val_shape = X_val_time.shape
    X_val_time_scaled = time_scaler.transform(X_val_time.reshape(-1, num_feats)).reshape(val_shape)
    test_shape = X_test_time.shape
    X_test_time_scaled = time_scaler.transform(X_test_time.reshape(-1, num_feats)).reshape(test_shape)

    fft_scaler = StandardScaler()
    fft_scaler.fit(X_train_fft)

    X_train_fft_scaled = fft_scaler.transform(X_train_fft)
    X_val_fft_scaled = fft_scaler.transform(X_val_fft)
    X_test_fft_scaled = fft_scaler.transform(X_test_fft)

    rr_scaler = StandardScaler()
    rr_scaler.fit(X_train_rr)

    X_train_rr_scaled = rr_scaler.transform(X_train_rr)
    X_val_rr_scaled = rr_scaler.transform(X_val_rr)
    X_test_rr_scaled = rr_scaler.transform(X_test_rr)

    save_scaler(time_scaler, TIME_SCALER_PATH)
    save_scaler(fft_scaler, FFT_SCALER_PATH)
    save_scaler(rr_scaler, RR_SCALER_PATH)
    logger.info(f"Saved fitted time scaler to {TIME_SCALER_PATH}")
    logger.info(f"Saved fitted FFT scaler to {FFT_SCALER_PATH}")
    logger.info(f"Saved fitted RR-interval scaler to {RR_SCALER_PATH}")

    # Save SHAP background reference data strictly from TRAINING data
    bg_indices = np.random.choice(len(X_train_time_scaled), size=min(100, len(X_train_time_scaled)), replace=False)
    shap_bg_data = {
        "time": X_train_time_scaled[bg_indices],
        "fft": X_train_fft_scaled[bg_indices],
        "rr": X_train_rr_scaled[bg_indices]
    }
    from ml.config import SHAP_BG_PATH
    import joblib
    joblib.dump(shap_bg_data, SHAP_BG_PATH)
    logger.info(f"Saved training-only SHAP background dataset to {SHAP_BG_PATH}")

    return (
        X_train_time_scaled, X_val_time_scaled, X_test_time_scaled,
        X_train_fft_scaled, X_val_fft_scaled, X_test_fft_scaled,
        X_train_rr_scaled, X_val_rr_scaled, X_test_rr_scaled,
        time_scaler, fft_scaler, rr_scaler
    )


def calculate_class_weights(y_train: np.ndarray) -> Dict[int, float]:
    """Calculates balanced class weights strictly from training labels."""
    unique_classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=y_train
    )
    class_weight_dict = {
        int(cls): float(min(weight, MAX_CLASS_WEIGHT))
        for cls, weight in zip(unique_classes, weights)
    }

    for cls_name, override_weight in CLASS_WEIGHT_OVERRIDES.items():
        cls_idx = CLASS_TO_IDX.get(cls_name)
        if cls_idx is not None and cls_idx in class_weight_dict:
            class_weight_dict[cls_idx] = float(override_weight)

    logger.info(f"Calculated Training Class Weights (capped at {MAX_CLASS_WEIGHT}, overrides: {CLASS_WEIGHT_OVERRIDES}):")
    for cls_idx, w in class_weight_dict.items():
        cls_name = IDX_TO_CLASS.get(cls_idx, str(cls_idx))
        logger.info(f"  Class {cls_name} (Index {cls_idx}): Weight = {w:.4f}")

    return class_weight_dict


def run_training_pipeline() -> None:
    """Executes the complete training workflow."""
    set_seed(RANDOM_SEED)

    config_dict = get_config_dict()
    save_json(config_dict, CONFIG_SAVE_PATH)
    save_json(
        {
            "class_mapping": CLASS_MAPPING,
            "class_names": CLASS_NAMES,
            "class_to_idx": CLASS_TO_IDX,
            "idx_to_class": IDX_TO_CLASS
        },
        LABEL_MAPPING_PATH
    )
    logger.info(f"Saved configuration to {CONFIG_SAVE_PATH}")

    (X_tr_time, X_tr_fft, X_tr_rr, y_tr), (X_va_time, X_va_fft, X_va_rr, y_va), (X_te_time, X_te_fft, X_te_rr, y_te) = load_mitbih_splits(DATASET_PATH)

    (
        X_tr_time_sc, X_va_time_sc, X_te_time_sc,
        X_tr_fft_sc, X_va_fft_sc, X_te_fft_sc,
        X_tr_rr_sc, X_va_rr_sc, X_te_rr_sc,
        time_scaler, fft_scaler, rr_scaler
    ) = fit_and_transform_scalers(
        X_tr_time, X_va_time, X_te_time,
        X_tr_fft, X_va_fft, X_te_fft,
        X_tr_rr, X_va_rr, X_te_rr
    )

    class_weight_dict = calculate_class_weights(y_tr)

    logger.info("Building BiLSTM + FFT + RR-Interval Feature Fusion Model...")
    model = build_bilstm_fft_model(
        sequence_length=TARGET_LENGTH,
        fft_size=FFT_SIZE,
        rr_size=RR_FEATURE_SIZE,
        num_classes=NUM_CLASSES,
        learning_rate=LEARNING_RATE
    )
    model.summary(print_fn=logger.info)

    checkpoint_cb = callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    early_stopping_cb = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True,
        mode="min",
        verbose=1
    )

    reduce_lr_cb = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        mode="min",
        verbose=1
    )

    callback_list = [checkpoint_cb, early_stopping_cb, reduce_lr_cb]

    logger.info(f"Starting model training for up to {EPOCHS} epochs with batch size {BATCH_SIZE}...")
    history = model.fit(
        x=[X_tr_time_sc, X_tr_fft_sc, X_tr_rr_sc],
        y=y_tr,
        validation_data=([X_va_time_sc, X_va_fft_sc, X_va_rr_sc], y_va),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=callback_list,
        verbose=1
    )

    # Keras logs the ReduceLROnPlateau-tracked value under "learning_rate" in
    # recent Keras versions and "lr" in older ones -- check both so this
    # doesn't silently save an empty list.
    lr_history = history.history.get("learning_rate", history.history.get("lr", []))

    history_dict = {
        "accuracy": [float(val) for val in history.history["accuracy"]],
        "val_accuracy": [float(val) for val in history.history.get("val_accuracy", [])],
        "loss": [float(val) for val in history.history["loss"]],
        "val_loss": [float(val) for val in history.history.get("val_loss", [])],
        "lr": [float(val) for val in lr_history]
    }

    history_save_path = METRICS_DIR / "training_history.json"
    save_json(history_dict, history_save_path)
    logger.info(f"Saved training history to {history_save_path}")

    curve_plot_path = PLOTS_DIR / "training_curves.png"
    plot_training_history(history_dict, curve_plot_path)
    logger.info(f"Saved training curve plot to {curve_plot_path}")

    logger.info("Training pipeline completed successfully! Model and artifacts saved.")


if __name__ == "__main__":
    run_training_pipeline()
