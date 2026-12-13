"""
Heartbeat Segmentation Module.

Extracts fixed-length heartbeat segments centered around R-peak annotation locations
with edge-boundary safety, padding, and length alignment.
"""

from typing import List, Tuple, Optional
import numpy as np

from ml.config import BEAT_BEFORE, BEAT_AFTER, TARGET_LENGTH


def extract_single_beat(
    ecg_signal: np.ndarray,
    r_peak: int,
    beat_before: int = BEAT_BEFORE,
    beat_after: int = BEAT_AFTER,
    target_length: int = TARGET_LENGTH
) -> Optional[np.ndarray]:
    """Extracts a single heartbeat segment centered around R-peak with boundary safety."""
    signal_length = len(ecg_signal)
    start_idx = r_peak - beat_before
    end_idx = r_peak + beat_after

    segment = np.zeros(target_length, dtype=np.float32)

    sig_start = max(0, start_idx)
    sig_end = min(signal_length, end_idx)

    if sig_start >= sig_end:
        return None

    seg_start = sig_start - start_idx
    seg_end = seg_start + (sig_end - sig_start)

    segment[seg_start:seg_end] = ecg_signal[sig_start:sig_end]

    if len(segment) != target_length:
        x_old = np.linspace(0, 1, len(segment))
        x_new = np.linspace(0, 1, target_length)
        segment = np.interp(x_new, x_old, segment)

    return segment


def segment_heartbeats(
    ecg_signal: np.ndarray,
    r_peaks: np.ndarray,
    annotations: Optional[List[str]] = None,
    beat_before: int = BEAT_BEFORE,
    beat_after: int = BEAT_AFTER,
    target_length: int = TARGET_LENGTH
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Segments all heartbeats from an ECG signal given R-peak sample locations."""
    beats_list = []
    valid_ann_list = []
    valid_peaks_list = []

    for i, r_peak in enumerate(r_peaks):
        beat_seg = extract_single_beat(
            ecg_signal=ecg_signal,
            r_peak=int(r_peak),
            beat_before=beat_before,
            beat_after=beat_after,
            target_length=target_length
        )
        if beat_seg is not None:
            beats_list.append(beat_seg)
            valid_peaks_list.append(r_peak)
            if annotations is not None:
                valid_ann_list.append(annotations[i])

    if len(beats_list) == 0:
        return np.empty((0, target_length), dtype=np.float32), [], np.empty(0, dtype=int)

    beats_array = np.array(beats_list, dtype=np.float32)
    valid_peaks_array = np.array(valid_peaks_list, dtype=int)

    return beats_array, valid_ann_list, valid_peaks_array
