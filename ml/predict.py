"""
Inference Module for Live ECG Signal Prediction & Django Web Application Integration.

Implements standalone ECG predictor class using exact training preprocessing,
segmentation, FFT extraction, and scaling pipelines. Supports single-beat
and continuous multi-beat ECG signal classification.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np
from scipy import signal
import wfdb.processing
import tensorflow as tf

from ml.config import (
    MODEL_PATH,
    TIME_SCALER_PATH,
    FFT_SCALER_PATH,
    RR_SCALER_PATH,
    LABEL_MAPPING_PATH,
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    SAMPLING_RATE,
    LOWCUT,
    HIGHCUT,
    FILTER_ORDER,
    NOTCH_FREQ,
    BEAT_BEFORE,
    BEAT_AFTER,
    TARGET_LENGTH,
    FFT_SIZE
)
from ml.preprocessing import preprocess_ecg_signal
from ml.segmentation import extract_single_beat, segment_heartbeats
from ml.fft_features import extract_fft_features
from ml.rr_features import compute_rr_features, compute_single_beat_rr_fallback
from ml.utils import setup_logger, load_scaler, load_json

logger = setup_logger("InferenceEngine")


class ECGPredictor:
    """Production-ready ECG Arrhythmia Inference Engine."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        time_scaler_path: Path = TIME_SCALER_PATH,
        fft_scaler_path: Path = FFT_SCALER_PATH,
        rr_scaler_path: Path = RR_SCALER_PATH
    ):
        self.model_path = Path(model_path)
        self.time_scaler_path = Path(time_scaler_path)
        self.fft_scaler_path = Path(fft_scaler_path)
        self.rr_scaler_path = Path(rr_scaler_path)

        self.model = None
        self.time_scaler = None
        self.fft_scaler = None
        self.rr_scaler = None
        self.class_names = CLASS_NAMES

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if not self.model_path.exists():
            logger.warning(f"Model file missing at {self.model_path}. Prediction unavailable until model is trained.")
            return
        if not self.time_scaler_path.exists() or not self.fft_scaler_path.exists() or not self.rr_scaler_path.exists():
            logger.warning("Scaler artifacts missing. Run training pipeline first.")
            return

        logger.info("Loading inference model and scaler artifacts...")
        self.model = tf.keras.models.load_model(str(self.model_path))
        self.time_scaler = load_scaler(self.time_scaler_path)
        self.fft_scaler = load_scaler(self.fft_scaler_path)
        self.rr_scaler = load_scaler(self.rr_scaler_path)
        logger.info("Inference engine successfully initialized.")

    def detect_r_peaks(self, preprocessed_ecg: np.ndarray, fs: float = SAMPLING_RATE) -> np.ndarray:
        """
        Detects R-peaks using the XQRS algorithm (wfdb.processing), a QRS-morphology-aware
        detector that tracks the shape/energy of the whole QRS complex rather than just
        raw amplitude peaks. This matters specifically for wide/abnormal QRS complexes
        (e.g. ventricular ectopic beats): a plain amplitude peak-finder tuned for normal
        narrow QRS shapes was found to miss or mislocate (by 60-90 samples) a majority of
        V-beats in testing, which silently corrupts the fixed-window beat segmentation
        downstream. XQRS falls back to the simpler peak-finder only if it errors out
        (e.g. on pathological/degenerate input), rather than failing the whole request.
        """
        try:
            peaks = wfdb.processing.xqrs_detect(sig=preprocessed_ecg.astype(np.float64), fs=fs, verbose=False)
            return np.asarray(peaks, dtype=int)
        except Exception as e:
            logger.warning(f"XQRS R-peak detection failed ({e}); falling back to simple peak detection.")
            min_distance = int(0.27 * fs)
            prominence = 0.5 * np.std(preprocessed_ecg)
            peaks, _ = signal.find_peaks(
                preprocessed_ecg,
                distance=min_distance,
                prominence=prominence
            )
            return peaks

    def predict_single_beat(self, beat_waveform: np.ndarray) -> Dict[str, Any]:
        """
        Predicts arrhythmia class for a single preprocessed heartbeat waveform.
        All prediction results come directly from the trained Keras model.
        Raises RuntimeError if trained model artifacts are missing.
        """
        if self.model is None or self.time_scaler is None or self.fft_scaler is None or self.rr_scaler is None:
            raise RuntimeError("Trained model not available. Please train the model before prediction.")

        if len(beat_waveform) != TARGET_LENGTH:
            x_old = np.linspace(0, 1, len(beat_waveform))
            x_new = np.linspace(0, 1, TARGET_LENGTH)
            beat_waveform = np.interp(x_new, x_old, beat_waveform)

        # time_scaler was fit on individual amplitude values reshaped to
        # (-1, 1) (see ml/train.py fit_and_transform_scalers), not on
        # TARGET_LENGTH-wide rows -- match that shape here.
        time_scaled_flat = self.time_scaler.transform(beat_waveform.reshape(-1, 1))
        X_time_input = time_scaled_flat.reshape(1, TARGET_LENGTH, 1)

        fft_raw = extract_fft_features(beat_waveform, fft_size=FFT_SIZE)
        X_fft_input = self.fft_scaler.transform(fft_raw)

        # No neighboring-beat context available for an isolated single beat --
        # fall back to a neutral (average, non-premature) RR feature vector.
        rr_raw = compute_single_beat_rr_fallback()
        X_rr_input = self.rr_scaler.transform(rr_raw)

        probs = self.model.predict([X_time_input, X_fft_input, X_rr_input], verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])

        probabilities_dict = {
            self.class_names[i]: float(probs[i])
            for i in range(len(self.class_names))
        }

        return {
            "predicted_class": pred_class,
            "confidence": confidence,
            "probabilities": probabilities_dict,
            "pred_idx": pred_idx,
            "scaled_time": X_time_input,
            "scaled_fft": X_fft_input,
            "scaled_rr": X_rr_input
        }

    def predict_continuous_ecg(
        self,
        raw_ecg_signal: np.ndarray,
        r_peaks: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Preprocesses continuous ECG signal, detects/segments all heartbeats, and computes
        an aggregated overall diagnosis using all valid analyzed beats.

        Multi-Beat Aggregation Strategy:
        --------------------------------
        1. Segments all valid heartbeats and computes predicted probabilities for each beat.
        2. Computes the mean probability vector across all analyzed beats:
           mean_probabilities = mean(probabilities_across_beats)
        3. Overall predicted class is the category with the highest mean probability:
           overall_predicted_class = class_names[argmax(mean_probabilities)]
        4. Overall confidence is the mean probability of the overall predicted class.

        Raises RuntimeError if trained model artifacts are missing. Never returns fabricated results.
        """
        if self.model is None or self.time_scaler is None or self.fft_scaler is None or self.rr_scaler is None:
            raise RuntimeError("Trained model not available. Please train the model before prediction.")

        if len(raw_ecg_signal) < TARGET_LENGTH:
            raise ValueError(f"ECG signal too short ({len(raw_ecg_signal)} samples). Minimum required: {TARGET_LENGTH}")

        # 1. Preprocess full ECG signal with exact training pipeline
        clean_signal = preprocess_ecg_signal(
            raw_signal=raw_ecg_signal,
            sampling_rate=SAMPLING_RATE,
            lowcut=LOWCUT,
            highcut=HIGHCUT,
            order=FILTER_ORDER,
            notch_freq=NOTCH_FREQ,
            normalize=True
        )

        # 2. Detect R-peaks if not provided
        if r_peaks is None or len(r_peaks) == 0:
            r_peaks = self.detect_r_peaks(clean_signal, fs=SAMPLING_RATE)

        if len(r_peaks) == 0:
            r_peaks = np.array([len(clean_signal) // 2])

        # 3. Segment beats
        beats_array, _, valid_r_peaks = segment_heartbeats(
            ecg_signal=clean_signal,
            r_peaks=r_peaks,
            beat_before=BEAT_BEFORE,
            beat_after=BEAT_AFTER,
            target_length=TARGET_LENGTH
        )

        if len(beats_array) == 0:
            beats_array = clean_signal[:TARGET_LENGTH].reshape(1, -1)
            valid_r_peaks = np.array([TARGET_LENGTH // 2])

        num_beats = len(beats_array)

        # 4. Feature Preparation & Scaling using fitted scalers ONLY
        # time_scaler was fit on individual amplitude values reshaped to
        # (-1, 1) (see ml/train.py fit_and_transform_scalers), not on
        # TARGET_LENGTH-wide rows -- match that shape here.
        time_scaled_flat = self.time_scaler.transform(beats_array.reshape(-1, 1))
        X_time_batch = time_scaled_flat.reshape(num_beats, TARGET_LENGTH, 1)

        fft_batch_raw = extract_fft_features(beats_array, fft_size=FFT_SIZE)
        X_fft_batch = self.fft_scaler.transform(fft_batch_raw)

        # valid_r_peaks gives the real, ordered R-peak positions for this
        # signal, so RR-interval context (unlike the isolated single-beat
        # path) reflects genuine neighboring-beat timing.
        rr_batch_raw = compute_rr_features(np.asarray(valid_r_peaks, dtype=int), sampling_rate=SAMPLING_RATE)
        X_rr_batch = self.rr_scaler.transform(rr_batch_raw)

        # 5. Model Inference on trained Keras model
        all_probs = self.model.predict([X_time_batch, X_fft_batch, X_rr_batch], batch_size=64, verbose=0)
        pred_indices = np.argmax(all_probs, axis=1)

        beat_results = []
        class_counts: Dict[str, int] = {cls: 0 for cls in self.class_names}

        for i in range(num_beats):
            p_idx = int(pred_indices[i])
            cls_name = self.class_names[p_idx]
            conf = float(all_probs[i, p_idx])
            class_counts[cls_name] += 1

            probs_dict = {
                self.class_names[j]: float(all_probs[i, j])
                for j in range(len(self.class_names))
            }

            beat_results.append({
                "beat_index": i,
                "r_peak_sample": int(valid_r_peaks[i]),
                "predicted_class": cls_name,
                "confidence": conf,
                "probabilities": probs_dict,
                "pred_idx": p_idx
            })

        # 6. Overall Multi-Beat Diagnosis Aggregation across all analyzed beats
        mean_probabilities = np.mean(all_probs, axis=0)  # Shape (NUM_CLASSES,)
        overall_pred_idx = int(np.argmax(mean_probabilities))
        overall_predicted_class = self.class_names[overall_pred_idx]
        overall_confidence = float(mean_probabilities[overall_pred_idx])

        overall_probabilities_dict = {
            self.class_names[j]: float(mean_probabilities[j])
            for j in range(len(self.class_names))
        }

        return {
            "overall_predicted_class": overall_predicted_class,
            "overall_confidence": overall_confidence,
            "overall_probabilities": overall_probabilities_dict,
            "overall_pred_idx": overall_pred_idx,
            "total_beats": num_beats,
            "class_summary": class_counts,
            "beat_predictions": beat_results,
            "scaled_time_batch": X_time_batch,
            "scaled_fft_batch": X_fft_batch,
            "scaled_rr_batch": X_rr_batch,
            "beats_array": beats_array,
            "valid_r_peaks": valid_r_peaks,
            "preprocessed_signal": clean_signal
        }



_PREDICTOR_INSTANCE: Optional[ECGPredictor] = None


def predict_ecg(
    ecg_signal: np.ndarray,
    r_peaks: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """Public entrypoint function for Django integration or standalone inference."""
    global _PREDICTOR_INSTANCE
    if _PREDICTOR_INSTANCE is None:
        _PREDICTOR_INSTANCE = ECGPredictor()

    return _PREDICTOR_INSTANCE.predict_continuous_ecg(raw_ecg_signal=ecg_signal, r_peaks=r_peaks)
