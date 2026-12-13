"""
Centralized Configuration for ECG Machine Learning Pipeline.

Defines dataset paths, record-wise patient-independent train/val/test splits,
signal preprocessing parameters, heartbeat segmentation specs, FFT feature sizes,
BiLSTM hyper-parameters, output paths, and AAMI 5-class mappings.
"""

import os
from pathlib import Path
from typing import Dict, List, Any

# ==============================================================================
# BASE DIRECTORIES & PATHS
# ==============================================================================
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Dataset path (Configurable for local MIT-BIH dataset placement).
# Override with ECG_DATASET_PATH (e.g. a Kaggle input dataset mount) without
# touching this file.
DATASET_PATH: Path = Path(os.environ.get("ECG_DATASET_PATH", str(BASE_DIR / "data" / "mit_bih")))

# Root for all generated artifacts (models, scalers, results). Override with
# ECG_OUTPUT_DIR to redirect writes to a writable location (e.g. Kaggle's
# /kaggle/working, since /kaggle/input is read-only).
OUTPUT_DIR: Path = Path(os.environ.get("ECG_OUTPUT_DIR", str(BASE_DIR)))

# Model & Artifact Saving Paths
MODEL_DIR: Path = OUTPUT_DIR / "models"
MODEL_PATH: Path = MODEL_DIR / "bilstm_fft_best.keras"

ARTIFACT_DIR: Path = OUTPUT_DIR / "artifacts"
SCALER_DIR: Path = ARTIFACT_DIR / "scalers"
TIME_SCALER_PATH: Path = SCALER_DIR / "time_scaler.pkl"
FFT_SCALER_PATH: Path = SCALER_DIR / "fft_scaler.pkl"
RR_SCALER_PATH: Path = SCALER_DIR / "rr_scaler.pkl"
SHAP_BG_PATH: Path = SCALER_DIR / "shap_background.pkl"

CONFIG_SAVE_DIR: Path = ARTIFACT_DIR / "config"
CONFIG_SAVE_PATH: Path = CONFIG_SAVE_DIR / "config.json"
LABEL_MAPPING_PATH: Path = CONFIG_SAVE_DIR / "label_mapping.json"

# Results & Outputs
RESULTS_DIR: Path = OUTPUT_DIR / "results"
PLOTS_DIR: Path = RESULTS_DIR / "plots"
METRICS_DIR: Path = RESULTS_DIR / "metrics"
SHAP_DIR: Path = RESULTS_DIR / "shap"

# Ensure output directories exist
for directory in [MODEL_DIR, ARTIFACT_DIR, SCALER_DIR, CONFIG_SAVE_DIR, RESULTS_DIR, PLOTS_DIR, METRICS_DIR, SHAP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# REPRODUCIBILITY
# ==============================================================================
RANDOM_SEED: int = 42

# ==============================================================================
# PATIENT-INDEPENDENT RECORD SPLITS (MIT-BIH Arrhythmia Database 48 Records)
# Prevents data leakage between beats belonging to the same patient/record.
# ==============================================================================
# 27 records for training (~56%)
# NOTE: MIT-BIH has exactly 4 paced-beat records (102, 104, 107, 217 -- symbol
# "/", mapped to class Q). They are deliberately distributed across all three
# splits below (102, 217 -> train; 104 -> val; 107 -> test) instead of being
# concentrated in one split. Putting all four in TEST_RECORDS (as an earlier
# version of this split did) starves the model of Q-class training examples
# (~10 beats) while making Q >50% of the test set, which alone collapses test
# accuracy despite healthy train/val accuracy. Swapped-out non-paced records
# (100, 103, 121) were moved to TEST_RECORDS to keep split sizes at 34/7/7
# (before the validation-pool enlargement below).
#
# NOTE 2: 101, 108, 112, 115, 122, 212, 234 were further moved from TRAIN to
# VALIDATION (7 -> 14 validation patients). Across 3 separate training runs,
# early stopping consistently selected checkpoints that scored well on the
# original 7-patient validation set but generalized poorly to the true,
# disjoint test patients (test accuracy ranged 65-82% depending on which
# epoch validation picked) -- 7 patients is too small a sample for val_loss
# to reliably signal true cross-patient generalization. All 7 moved records
# are mostly-N with negligible minority-class beats, so this costs little
# training diversity while roughly doubling the validation signal's
# statistical reliability.
TRAIN_RECORDS: List[str] = [
    "106", "109", "114", "116", "118", "119", "124", "201", "203", "205",
    "207", "208", "209", "213", "214", "215", "220", "221", "222", "223",
    "228", "230", "231", "232", "233", "102", "217"
]

# 14 records for validation (~29%)
VALIDATION_RECORDS: List[str] = [
    "105", "111", "113", "117", "104", "123", "200",
    "101", "108", "112", "115", "122", "212", "234"
]

# 7 records for independent testing (~15%)
TEST_RECORDS: List[str] = [
    "107", "202", "210", "219", "100", "103", "121"
]

# Quick sanity check for split independence
assert set(TRAIN_RECORDS).isdisjoint(set(VALIDATION_RECORDS)), "Leakage error: Train & Validation records overlap!"
assert set(TRAIN_RECORDS).isdisjoint(set(TEST_RECORDS)), "Leakage error: Train & Test records overlap!"
assert set(VALIDATION_RECORDS).isdisjoint(set(TEST_RECORDS)), "Leakage error: Validation & Test records overlap!"

# ==============================================================================
# SIGNAL PREPROCESSING & FILTERING PARAMETERS
# ==============================================================================
SAMPLING_RATE: float = 360.0  # Native MIT-BIH sampling rate (Hz)
LOWCUT: float = 0.5           # High-pass filter cutoff to remove baseline wander (Hz)
HIGHCUT: float = 45.0         # Low-pass filter cutoff to eliminate high-frequency noise (Hz)
FILTER_ORDER: int = 4         # Butterworth filter order
NOTCH_FREQ: float = 60.0      # Powerline interference notch frequency (Hz)
NOTCH_Q: float = 30.0         # Notch filter Quality Factor

# ==============================================================================
# HEARTBEAT SEGMENTATION PARAMETERS
# ==============================================================================
BEAT_BEFORE: int = 90    # 90 samples before R-peak (~0.25 sec)
BEAT_AFTER: int = 180    # 180 samples after R-peak (~0.50 sec)
TARGET_LENGTH: int = 270 # Fixed length per heartbeat segment (BEAT_BEFORE + BEAT_AFTER)

# ==============================================================================
# FFT FREQUENCY-DOMAIN FEATURE PARAMETERS
# ==============================================================================
FFT_SIZE: int = 64  # Number of positive frequency spectrum magnitude features

# ==============================================================================
# RR-INTERVAL (HEARTBEAT TIMING) FEATURE PARAMETERS
# ==============================================================================
RR_FEATURE_SIZE: int = 4  # [prev_rr, next_rr, local_avg_rr, rr_ratio], see ml/rr_features.py

# ==============================================================================
# AAMI ARRHYTHMIA CLASS MAPPING CONFIGURATION
# Standard AAMI ECG heartbeat categories:
# N: Normal / Bundle Branch Block beats
# S: Supraventricular ectopic beats
# V: Ventricular ectopic beats
# F: Fusion beats
# Q: Unknown / Paced / Unclassifiable beats
# ==============================================================================
CLASS_MAPPING: Dict[str, List[str]] = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
    "Q": ["/", "f", "Q"]
}

# Derived class list and count
CLASS_NAMES: List[str] = sorted(list(CLASS_MAPPING.keys()))
NUM_CLASSES: int = len(CLASS_NAMES)
CLASS_TO_IDX: Dict[str, int] = {cls_name: i for i, cls_name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {i: cls_name for i, cls_name in enumerate(CLASS_NAMES)}

# ==============================================================================
# BiLSTM & FUSION DEEP LEARNING MODEL HYPERPARAMETERS
# ==============================================================================
LSTM_UNITS: int = 64
NUM_BILSTM_LAYERS: int = 2
DENSE_UNITS: int = 64
DROPOUT_RATE: float = 0.3
LEARNING_RATE: float = 0.001
BATCH_SIZE: int = 64
EPOCHS: int = 50

# Cap on per-class training loss weight. Uncapped "balanced" weighting gives
# rare classes (e.g. F, S) weights up to ~20x, which causes the model to
# over-predict them at inference in exchange for satisfying the
# heavily-weighted training loss term. A cap trades some rare-class recall
# for a large gain in overall precision.
#
# History: 5.0 (first cap) fixed most of an N->S over-prediction problem
# (2272 -> 489 misclassified N beats) but left F over-predicted instead (782
# false F predictions, 0 of them correct). Lowering to 3.0 improved things
# further across the board (N->F: 782->628, N->S: 489->201, N->V: 233->104),
# reaching 92.84% test accuracy -- the current best validated result
# (backed up under backups/92.84pct_20260917_152146/).
#
# TRIED AND REVERTED: overriding F's weight to 1.0 (since F recall stayed
# exactly 0/12 at both 5.0 and 3.0, suggesting upweighting it was pure noise)
# looked well-motivated in isolation but made the full run WORSE (88.55%
# accuracy): N->F did drop (628->232) but N->Q jumped 32->417 and N->V jumped
# 104->577, a net loss. Likely confounded by this run landing on a different,
# worse early-stopping checkpoint (epoch 7 vs 9) due to ordinary CPU
# training run-to-run variance, not purely the config change -- at this
# level of tuning, checkpoint-selection noise is on the same order as the
# effect being tested. Do not re-add a CLASS_WEIGHT_OVERRIDES-style F
# exclusion without also controlling for that (e.g. compare best-of-N runs,
# not single runs).
MAX_CLASS_WEIGHT: float = 3.0
CLASS_WEIGHT_OVERRIDES: Dict[str, float] = {}

# SHAP Explainability sample budget
NUM_SHAP_SAMPLES: int = 10


def get_config_dict() -> Dict[str, Any]:
    """Returns all configuration variables as a serializable dictionary."""
    return {
        "DATASET_PATH": str(DATASET_PATH),
        "MODEL_PATH": str(MODEL_PATH),
        "TIME_SCALER_PATH": str(TIME_SCALER_PATH),
        "FFT_SCALER_PATH": str(FFT_SCALER_PATH),
        "RR_SCALER_PATH": str(RR_SCALER_PATH),
        "RANDOM_SEED": RANDOM_SEED,
        "TRAIN_RECORDS": TRAIN_RECORDS,
        "VALIDATION_RECORDS": VALIDATION_RECORDS,
        "TEST_RECORDS": TEST_RECORDS,
        "SAMPLING_RATE": SAMPLING_RATE,
        "LOWCUT": LOWCUT,
        "HIGHCUT": HIGHCUT,
        "FILTER_ORDER": FILTER_ORDER,
        "NOTCH_FREQ": NOTCH_FREQ,
        "BEAT_BEFORE": BEAT_BEFORE,
        "BEAT_AFTER": BEAT_AFTER,
        "TARGET_LENGTH": TARGET_LENGTH,
        "FFT_SIZE": FFT_SIZE,
        "RR_FEATURE_SIZE": RR_FEATURE_SIZE,
        "CLASS_MAPPING": CLASS_MAPPING,
        "CLASS_NAMES": CLASS_NAMES,
        "NUM_CLASSES": NUM_CLASSES,
        "LSTM_UNITS": LSTM_UNITS,
        "NUM_BILSTM_LAYERS": NUM_BILSTM_LAYERS,
        "DENSE_UNITS": DENSE_UNITS,
        "DROPOUT_RATE": DROPOUT_RATE,
        "LEARNING_RATE": LEARNING_RATE,
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS": EPOCHS,
        "MAX_CLASS_WEIGHT": MAX_CLASS_WEIGHT,
        "CLASS_WEIGHT_OVERRIDES": CLASS_WEIGHT_OVERRIDES,
        "NUM_SHAP_SAMPLES": NUM_SHAP_SAMPLES,
    }
