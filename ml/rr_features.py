"""
RR-Interval (Heartbeat Timing) Feature Extraction Module.

Computes previous/next/local-average RR intervals and a prematurity ratio
from an ordered sequence of R-peak sample positions belonging to a single
record. These are the standard literature features for distinguishing
ectopic beats (S, V) from Normal beats using rhythm timing rather than
morphology alone -- information the time-domain and FFT branches cannot see
since they only look at one isolated beat window.
"""

from typing import List
import numpy as np

DEFAULT_RR_SECONDS: float = 0.8  # ~75 bpm fallback for degenerate single-beat records
LOCAL_AVG_WINDOW: int = 5


def compute_rr_features(
    peak_samples: np.ndarray,
    sampling_rate: float
) -> np.ndarray:
    """
    Computes [prev_rr, next_rr, local_avg_rr, rr_ratio] (seconds) for every
    peak in an ordered, ascending sequence of R-peak sample positions from
    the same record.
    """
    n = len(peak_samples)
    if n == 0:
        return np.empty((0, 4), dtype=np.float32)

    intervals_sec = np.diff(peak_samples).astype(np.float64) / float(sampling_rate)

    prev_rr = np.empty(n, dtype=np.float64)
    next_rr = np.empty(n, dtype=np.float64)

    if n == 1:
        prev_rr[:] = DEFAULT_RR_SECONDS
        next_rr[:] = DEFAULT_RR_SECONDS
    else:
        prev_rr[0] = intervals_sec[0]
        prev_rr[1:] = intervals_sec
        next_rr[-1] = intervals_sec[-1]
        next_rr[:-1] = intervals_sec

    local_avg_rr = np.empty(n, dtype=np.float64)
    for i in range(n):
        window_start = max(0, i - LOCAL_AVG_WINDOW)
        preceding = intervals_sec[window_start:i]
        if len(preceding) > 0:
            local_avg_rr[i] = float(np.mean(preceding))
        else:
            local_avg_rr[i] = next_rr[i] if n > 1 else DEFAULT_RR_SECONDS

    rr_ratio = prev_rr / np.maximum(local_avg_rr, 1e-6)

    features = np.stack([prev_rr, next_rr, local_avg_rr, rr_ratio], axis=1)
    return features.astype(np.float32)


def compute_single_beat_rr_fallback() -> np.ndarray:
    """
    Neutral RR feature vector for contexts with no neighboring-beat
    information available (e.g. a single isolated beat with no record
    context). Represents an average, non-premature heartbeat.
    """
    return np.array(
        [[DEFAULT_RR_SECONDS, DEFAULT_RR_SECONDS, DEFAULT_RR_SECONDS, 1.0]],
        dtype=np.float32
    )
