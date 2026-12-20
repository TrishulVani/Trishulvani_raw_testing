import numpy as np
from scipy.signal import correlate, correlation_lags


def align_reference(primary, reference, sr=16000, max_delay_ms=50.0):
    """
    Time-align reference microphone signal to primary microphone signal.

    Returns:
        primary_aligned (np.ndarray): trimmed primary signal (float32)
        reference_aligned (np.ndarray): shifted reference signal (float32)
        lag (int): estimated sample shift applied to reference
        corr_score (float): normalized peak correlation in [0, 1]
    """
    primary = np.asarray(primary, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    n = min(len(primary), len(reference))
    if n == 0:
        raise ValueError("Input audio is empty.")

    primary = primary[:n]
    reference = reference[:n]

    # Remove DC offset so mean bias does not skew correlation
    p_zero = primary - np.mean(primary)
    r_zero = reference - np.mean(reference)

    # Full cross-correlation via FFT
    corr = correlate(p_zero, r_zero, mode="full", method="fft")
    lags = correlation_lags(n, n, mode="full")

    # Restrict lag search to a physically realistic window
    max_lag = int(sr * (max_delay_ms / 1000.0))
    valid_mask = np.abs(lags) <= max_lag
    corr_valid = corr[valid_mask]
    lags_valid = lags[valid_mask]

    # Use abs() so inverted mic polarity is still detected
    peak_idx = int(np.argmax(np.abs(corr_valid)))
    lag = int(lags_valid[peak_idx])
    peak_corr = corr_valid[peak_idx]

    # Shift reference to align with primary
    if lag > 0:
        reference_aligned = np.concatenate((np.zeros(lag), reference[:-lag]))
    elif lag < 0:
        reference_aligned = np.concatenate((reference[-lag:], np.zeros(-lag)))
    else:
        reference_aligned = reference.copy()

    # Normalized correlation score (0 = uncorrelated, 1 = identical shape)
    denom = np.sqrt(np.sum(p_zero ** 2) * np.sum(r_zero ** 2)) + 1e-12
    corr_score = float(np.clip(abs(peak_corr) / denom, 0.0, 1.0))

    return (
        primary.astype(np.float32),
        reference_aligned.astype(np.float32),
        lag,
        corr_score,
    )