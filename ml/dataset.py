"""
MIT-BIH Dataset Processing & Record-Wise Data Splitter.

Parses WFDB records (.dat, .hea, .atr), maps annotations to AAMI 5-class standards,
applies zero-leakage patient-independent record splits, performs signal preprocessing,
heartbeat segmentation, and FFT feature extraction.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import wfdb

from ml.config import (
    DATASET_PATH,
    TRAIN_RECORDS,
    VALIDATION_RECORDS,
    TEST_RECORDS,
    CLASS_MAPPING,
    CLASS_TO_IDX,
    CLASS_NAMES,
    SAMPLING_RATE,
    LOWCUT,
    HIGHCUT,
    FILTER_ORDER,
    NOTCH_FREQ,
    BEAT_BEFORE,
    BEAT_AFTER,
    TARGET_LENGTH,
    FFT_SIZE,
    RR_FEATURE_SIZE
)
from ml.preprocessing import preprocess_ecg_signal
from ml.segmentation import segment_heartbeats
from ml.fft_features import extract_fft_features
from ml.rr_features import compute_rr_features
from ml.utils import setup_logger

logger = setup_logger("DatasetLoader")


class MITBIHDataset:
    """Loader for MIT-BIH Arrhythmia Database supporting record-wise splits."""

    def __init__(self, dataset_path: Optional[Path] = None):
        self.dataset_path = Path(dataset_path or DATASET_PATH)
        self.class_mapping = CLASS_MAPPING
        self.class_to_idx = CLASS_TO_IDX
        self.symbol_to_class = self._build_symbol_to_class_map()

    def _build_symbol_to_class_map(self) -> Dict[str, str]:
        symbol_map = {}
        for target_class, symbol_list in self.class_mapping.items():
            for sym in symbol_list:
                symbol_map[sym] = target_class
        return symbol_map

    def discover_records(self) -> List[str]:
        if not self.dataset_path.exists():
            logger.warning(f"Dataset path does not exist: {self.dataset_path}")
            return []
        
        dat_files = list(self.dataset_path.glob("*.dat"))
        record_names = sorted(list(set(f.stem for f in dat_files)))
        return record_names

    def load_record(
        self,
        record_name: str,
        lead_index: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        record_base = str(self.dataset_path / record_name)
        try:
            record = wfdb.rdrecord(record_base)
            annotation = wfdb.rdann(record_base, "atr")

            if record.p_signal.ndim > 1:
                signal_data = record.p_signal[:, lead_index]
            else:
                signal_data = record.p_signal.flatten()

            r_peaks = annotation.sample
            symbols = annotation.symbol

            return signal_data, r_peaks, symbols

        except Exception as e:
            logger.error(f"Failed to load MIT-BIH record {record_name}: {e}")
            raise FileNotFoundError(
                f"Could not load WFDB files for record {record_name} in {self.dataset_path}. "
                "Ensure .dat, .hea, and .atr files exist in DATASET_PATH."
            )

    def process_record(
        self,
        record_name: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
        raw_signal, r_peaks, symbols = self.load_record(record_name)

        preprocessed_signal = preprocess_ecg_signal(
            raw_signal=raw_signal,
            sampling_rate=SAMPLING_RATE,
            lowcut=LOWCUT,
            highcut=HIGHCUT,
            order=FILTER_ORDER,
            notch_freq=NOTCH_FREQ,
            normalize=True
        )

        beats, valid_symbols, valid_peaks = segment_heartbeats(
            ecg_signal=preprocessed_signal,
            r_peaks=r_peaks,
            annotations=symbols,
            beat_before=BEAT_BEFORE,
            beat_after=BEAT_AFTER,
            target_length=TARGET_LENGTH
        )

        valid_beats = []
        valid_fft = []
        valid_labels = []
        kept_peaks = []
        ignored_counts: Dict[str, int] = {}

        for i, sym in enumerate(valid_symbols):
            if sym in self.symbol_to_class:
                target_class = self.symbol_to_class[sym]
                class_idx = self.class_to_idx[target_class]
                beat_waveform = beats[i]

                fft_feat = extract_fft_features(beat_waveform, fft_size=FFT_SIZE).flatten()

                valid_beats.append(beat_waveform)
                valid_fft.append(fft_feat)
                valid_labels.append(class_idx)
                kept_peaks.append(int(valid_peaks[i]))
            else:
                ignored_counts[sym] = ignored_counts.get(sym, 0) + 1

        if not valid_beats:
            return (
                np.empty((0, TARGET_LENGTH), dtype=np.float32),
                np.empty((0, FFT_SIZE), dtype=np.float32),
                np.empty((0, RR_FEATURE_SIZE), dtype=np.float32),
                np.empty(0, dtype=int),
                ignored_counts
            )

        beats_array = np.array(valid_beats, dtype=np.float32)
        fft_array = np.array(valid_fft, dtype=np.float32)
        labels_array = np.array(valid_labels, dtype=int)
        # kept_peaks is in ascending sample order (same order as valid_symbols),
        # which is exactly what RR-interval computation needs: consecutive
        # true beats within this record, independent of which ones later get
        # dropped as non-beat annotations.
        rr_array = compute_rr_features(np.array(kept_peaks, dtype=int), sampling_rate=SAMPLING_RATE)

        return beats_array, fft_array, rr_array, labels_array, ignored_counts

    def load_split_dataset(
        self,
        records_list: List[str],
        split_name: str = "Split"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        logger.info(f"Loading {split_name} dataset from {len(records_list)} records...")

        all_beats = []
        all_fft = []
        all_rr = []
        all_labels = []
        total_ignored = 0

        for rec in records_list:
            try:
                beats, fft_feats, rr_feats, labels, ignored = self.process_record(rec)
                if len(labels) > 0:
                    all_beats.append(beats)
                    all_fft.append(fft_feats)
                    all_rr.append(rr_feats)
                    all_labels.append(labels)
                total_ignored += sum(ignored.values())
            except FileNotFoundError as e:
                logger.error(str(e))
                raise

        if not all_beats:
            raise RuntimeError(f"No valid heartbeat samples extracted for {split_name} split.")

        X_time = np.vstack(all_beats)
        X_fft = np.vstack(all_fft)
        X_rr = np.vstack(all_rr)
        y = np.concatenate(all_labels)

        X_time = np.expand_dims(X_time, axis=-1)

        self.report_split_statistics(y, split_name, total_ignored)

        return X_time, X_fft, X_rr, y

    def report_split_statistics(
        self,
        y: np.ndarray,
        split_name: str,
        ignored_count: int
    ) -> None:
        total_samples = len(y)
        logger.info(f"=== {split_name.upper()} SPLIT SUMMARY ===")
        logger.info(f"Total extracted beats: {total_samples}")
        logger.info(f"Ignored non-beat annotations: {ignored_count}")

        unique, counts = np.unique(y, return_counts=True)
        class_counts = dict(zip(unique, counts))

        for idx, cls_name in enumerate(CLASS_NAMES):
            count = class_counts.get(idx, 0)
            pct = (count / total_samples * 100) if total_samples > 0 else 0.0
            logger.info(f"  Class {cls_name} (Index {idx}): {count:7d} beats ({pct:6.2f}%)")


def load_mitbih_splits(
    dataset_path: Optional[Path] = None
) -> Tuple[
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
]:
    loader = MITBIHDataset(dataset_path=dataset_path)

    train_data = loader.load_split_dataset(TRAIN_RECORDS, split_name="Train")
    val_data = loader.load_split_dataset(VALIDATION_RECORDS, split_name="Validation")
    test_data = loader.load_split_dataset(TEST_RECORDS, split_name="Test")

    return train_data, val_data, test_data
