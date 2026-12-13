"""
Model Evaluation Script for Independent Test Set.

Evaluates the trained BiLSTM + FFT model strictly on patient-independent test records.
Computes multi-class classification metrics (Accuracy, Precision, Recall/Sensitivity, Macro F1,
Weighted F1, Per-class metrics), confusion matrix, overfitting analysis, and saves evaluation reports.
"""

from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from ml.config import (
    DATASET_PATH,
    MODEL_PATH,
    TIME_SCALER_PATH,
    FFT_SCALER_PATH,
    RR_SCALER_PATH,
    TEST_RECORDS,
    CLASS_NAMES,
    METRICS_DIR,
    PLOTS_DIR
)
from ml.dataset import MITBIHDataset
from ml.utils import (
    setup_logger,
    load_scaler,
    load_json,
    save_json,
    plot_confusion_matrix,
    plot_per_class_f1
)

logger = setup_logger("Evaluation")


def run_evaluation_pipeline() -> Dict[str, Any]:
    """Executes model evaluation strictly on independent test records."""
    logger.info("Starting evaluation on independent TEST set records...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run training first using 'python -m ml.train'."
        )

    logger.info(f"Loading trained Keras model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(str(MODEL_PATH))

    time_scaler = load_scaler(TIME_SCALER_PATH)
    fft_scaler = load_scaler(FFT_SCALER_PATH)
    rr_scaler = load_scaler(RR_SCALER_PATH)

    loader = MITBIHDataset(dataset_path=DATASET_PATH)
    X_test_time, X_test_fft, X_test_rr, y_test = loader.load_split_dataset(TEST_RECORDS, split_name="Test")

    num_samples, seq_len, num_feats = X_test_time.shape
    X_test_time_2d = X_test_time.reshape(-1, num_feats)
    X_test_time_scaled = time_scaler.transform(X_test_time_2d).reshape(X_test_time.shape)
    X_test_fft_scaled = fft_scaler.transform(X_test_fft)
    X_test_rr_scaled = rr_scaler.transform(X_test_rr)

    logger.info("Generating predictions for test samples...")
    y_pred_probs = model.predict([X_test_time_scaled, X_test_fft_scaled, X_test_rr_scaled], batch_size=64, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    macro_precision = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_precision = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))

    macro_recall = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_recall = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))

    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    per_class_precision = precision_score(y_test, y_pred, average=None, zero_division=0)
    per_class_recall = recall_score(y_test, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)

    cm = confusion_matrix(y_test, y_pred)
    clr_dict = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    clr_text = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
    )

    logger.info("==================================================")
    logger.info("           INDEPENDENT TEST SET PERFORMANCE        ")
    logger.info("==================================================")
    logger.info(f"Accuracy         : {acc:.4f} ({acc*100:.2f}%)")
    logger.info(f"Macro Precision  : {macro_precision:.4f}")
    logger.info(f"Macro Recall     : {macro_recall:.4f}")
    logger.info(f"Macro F1-Score   : {macro_f1:.4f}")
    logger.info(f"Weighted F1-Score: {weighted_f1:.4f}")
    logger.info("--------------------------------------------------")
    logger.info("Classification Report:\n" + clr_text)

    history_file = METRICS_DIR / "training_history.json"
    if history_file.exists():
        history = load_json(history_file)
        val_losses = history.get("val_loss") or []
        train_accs = history.get("accuracy") or []
        if val_losses and train_accs:
            # EarlyStopping(restore_best_weights=True) reverts the saved model to
            # the epoch with the lowest val_loss, which is usually NOT the last
            # trained epoch. Compare test accuracy against THAT epoch's train
            # accuracy, not the last epoch's, or the "overfitting gap" is meaningless.
            best_epoch_idx = int(np.argmin(val_losses))
            best_epoch_tr_acc = train_accs[best_epoch_idx]
            gap = best_epoch_tr_acc - acc
            logger.info(
                f"Overfitting Check -> Best Epoch: {best_epoch_idx + 1} (lowest val_loss), "
                f"Train Acc at that epoch: {best_epoch_tr_acc:.4f}, Test Acc: {acc:.4f}, Gap: {gap:.4f}"
            )
            if gap > 0.10:
                logger.warning(
                    "[WARNING] Possible overfitting detected! Training accuracy (at the "
                    f"restored best-val_loss epoch) is {gap*100:.2f}% higher than test accuracy."
                )

    metrics_summary = {
        "accuracy": acc,
        "macro_precision": macro_precision,
        "weighted_precision": weighted_precision,
        "macro_recall": macro_recall,
        "weighted_recall": weighted_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": {
            cls_name: {
                "precision": float(per_class_precision[i]),
                "recall": float(per_class_recall[i]),
                "f1_score": float(per_class_f1[i])
            }
            for i, cls_name in enumerate(CLASS_NAMES)
        },
        "classification_report": clr_dict
    }

    metrics_save_path = METRICS_DIR / "metrics.json"
    report_save_path = METRICS_DIR / "classification_report.txt"

    save_json(metrics_summary, metrics_save_path)
    with open(report_save_path, "w", encoding="utf-8") as f:
        f.write(clr_text)

    logger.info(f"Saved metric summary to {metrics_save_path}")
    logger.info(f"Saved classification report text to {report_save_path}")

    cm_plot_path = PLOTS_DIR / "confusion_matrix.png"
    plot_confusion_matrix(cm, CLASS_NAMES, cm_plot_path)
    logger.info(f"Saved Confusion Matrix plot to {cm_plot_path}")

    f1_plot_path = PLOTS_DIR / "per_class_f1.png"
    plot_per_class_f1(CLASS_NAMES, [float(f) for f in per_class_f1], f1_plot_path)
    logger.info(f"Saved Per-Class F1 plot to {f1_plot_path}")

    return metrics_summary


if __name__ == "__main__":
    run_evaluation_pipeline()
