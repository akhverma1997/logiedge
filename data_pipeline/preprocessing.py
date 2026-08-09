"""
LogiEdge — Preprocessing Pipeline (Component C, Task C2 + C3)

Sequence (exactly as specified in the problem statement):

  1. Filtering        : 5-sample moving average on temperature and vibration.
  2. Feature extraction: per 30-second sliding window, step = 10 seconds ->
                         a 6-value feature vector:
                           [temp_mean, temp_std, temp_roc(C/min),
                            vib_rms, vib_peak, vib_kurtosis]
  3. Normalisation    : (x - mean) / std, using stats computed ONCE from 10
                         minutes of clean Normal output and saved to
                         training_stats.npy. Stats are LOADED at runtime and
                         never recomputed from live data.

  Data fusion (Task C3): feature-level fusion. Each sensor's features are
  extracted independently, then CONCATENATED into one 6-value joint vector
  before the model. Rationale is documented in mqtt_architecture.md.

This module is import-safe (no side effects) and is used by:
  - generate_dataset.py  (builds the labelled training set)
  - inference_service.py (runs live inside the Docker container)
  - drift_monitor.py     (feeds the PSI monitor)
"""
import numpy as np
from scipy.stats import kurtosis

# --- window geometry --------------------------------------------------------
WINDOW_SEC = 30
STEP_SEC = 10
MA_SAMPLES = 5                     # 5-sample moving average
FEATURE_NAMES = ["temp_mean", "temp_std", "temp_roc",
                 "vib_rms", "vib_peak", "vib_kurtosis"]
N_FEATURES = len(FEATURE_NAMES)


def moving_average(x, n=MA_SAMPLES):
    """Causal 5-sample moving average; short prefixes use a shrinking window."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    out = np.empty_like(x)
    csum = np.cumsum(np.insert(x, 0, 0.0))
    for i in range(x.size):
        lo = max(0, i - n + 1)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def extract_features(temp_vals, temp_ts, vib_vals):
    """
    Compute the 6-value feature vector for a single window.

    temp_vals/temp_ts : temperature samples + their timestamps (1 Hz)
    vib_vals          : vibration samples in the same window (0.5 Hz)

    temp_roc is degrees-C per MINUTE, estimated by a least-squares slope over
    the window (robust to noise) and scaled to per-minute.
    """
    temp_vals = np.asarray(temp_vals, dtype=float)
    temp_ts = np.asarray(temp_ts, dtype=float)
    vib_vals = np.asarray(vib_vals, dtype=float)

    temp_mean = float(np.mean(temp_vals)) if temp_vals.size else 0.0
    temp_std = float(np.std(temp_vals)) if temp_vals.size else 0.0

    # rate-of-change: slope of temp vs time (s) -> C/s -> C/min
    if temp_vals.size >= 2 and (temp_ts.max() - temp_ts.min()) > 0:
        t0 = temp_ts - temp_ts.min()
        slope_per_sec = float(np.polyfit(t0, temp_vals, 1)[0])
    else:
        slope_per_sec = 0.0
    temp_roc = slope_per_sec * 60.0

    if vib_vals.size:
        vib_rms = float(np.sqrt(np.mean(vib_vals ** 2)))
        vib_peak = float(np.max(np.abs(vib_vals)))
        # Fisher kurtosis (0 == normal); needs >=4 points to be meaningful
        vib_kurt = float(kurtosis(vib_vals, fisher=True, bias=False)) if vib_vals.size >= 4 else 0.0
    else:
        vib_rms = vib_peak = vib_kurt = 0.0

    return np.array([temp_mean, temp_std, temp_roc,
                     vib_rms, vib_peak, vib_kurt], dtype=np.float32)


def window_stream(temp, vib, window_sec=WINDOW_SEC, step_sec=STEP_SEC):
    """
    Slide a 30 s / 10 s window over already-collected, MA-filtered streams and
    yield one 6-value feature vector per window.

    temp : list of (ts, value)   at 1 Hz
    vib  : list of (ts, value)   at 0.5 Hz
    Returns np.ndarray of shape (n_windows, 6).
    """
    if not temp:
        return np.empty((0, N_FEATURES), dtype=np.float32)

    temp = sorted(temp)
    vib = sorted(vib)
    t_ts = np.array([t for t, _ in temp])
    t_v = np.array([v for _, v in temp])
    v_ts = np.array([t for t, _ in vib]) if vib else np.array([])
    v_v = np.array([v for _, v in vib]) if vib else np.array([])

    # filter (5-sample moving average) before feature extraction
    t_v = moving_average(t_v)
    if v_v.size:
        v_v = moving_average(v_v)

    t_start, t_end = t_ts.min(), t_ts.max()
    feats = []
    w0 = t_start
    while w0 + window_sec <= t_end + 1e-9:
        w1 = w0 + window_sec
        tmask = (t_ts >= w0) & (t_ts < w1)
        vmask = (v_ts >= w0) & (v_ts < w1) if v_ts.size else np.array([], dtype=bool)
        if tmask.sum() >= 2:
            feats.append(extract_features(
                t_v[tmask], t_ts[tmask],
                v_v[vmask] if v_ts.size else np.array([])))
        w0 += step_sec
    return np.array(feats, dtype=np.float32) if feats else np.empty((0, N_FEATURES), dtype=np.float32)


# --- normalisation ----------------------------------------------------------
def compute_stats(features):
    """Compute per-feature mean/std from clean Normal data. Returns (2, 6)."""
    features = np.asarray(features, dtype=np.float64)
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std < 1e-6] = 1e-6                 # guard against divide-by-zero
    return np.stack([mean, std]).astype(np.float32)


def save_stats(stats, path):
    np.save(path, stats)


def load_stats(path):
    return np.load(path)


NORM_CLIP = 10.0            # clamp z-scores to +/-10 sigma


def normalise(features, stats):
    """
    Apply (x - mean) / std using the SAVED stats (never recompute live), then
    clamp to +/-NORM_CLIP sigma.

    Clamping matters here: an anomaly can push a feature (e.g. temperature mean)
    tens of degrees away from the clean-data mean, giving a raw z-score in the
    hundreds. Left unclamped that single feature dominates the MLP's first layer
    and destroys INT8 quantisation resolution for every other feature. A +/-10
    sigma clamp keeps "far outside normal" saturated at a bounded value while
    preserving ordering, which is all the classifier needs.
    """
    mean, std = stats[0], stats[1]
    z = (np.asarray(features, dtype=np.float32) - mean) / std
    return np.clip(z, -NORM_CLIP, NORM_CLIP).astype(np.float32)
