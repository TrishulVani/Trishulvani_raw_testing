import numpy as np

from alignment import align_reference
from nlms import nlms


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def _match_length(x, target_len):
    if len(x) > target_len:
        return x[:target_len]
    if len(x) < target_len:
        return np.pad(x, (0, target_len - len(x)))
    return x


def hybrid_process(
    primary,
    reference,
    rnnoise_fn,
    sr=16000,
    filter_length=128,
    mu=0.01,
    corr_threshold=0.25,
    max_delay_ms=50.0,
    return_info=False,
):
    """
    Hybrid speech enhancement:
        Alignment + Reference Gate -> NLMS (if suitable) -> RNNoise

    If return_info=True, returns (enhanced, info_dict).
    Otherwise returns enhanced (backwards-compatible with dashboard).
    """
    primary = np.asarray(primary, dtype=np.float32)
    if primary.size == 0:
        raise ValueError("Input audio is empty.")

    target_len = len(primary)
    primary = primary - float(np.mean(primary))  # remove DC offset

    info = {
        "mode": "rnnoise_only",
        "lag_samples": 0,
        "corr_score": 0.0,
        "nlms_used": False,
        "fallback_reason": None,
    }

    stage_input = primary

    # Check whether a usable reference signal is available
    if reference is None:
        info["fallback_reason"] = "no_reference"
    else:
        reference = np.asarray(reference, dtype=np.float32)
        if reference.size == 0 or _rms(reference) < 1e-5:
            info["fallback_reason"] = "silent_reference"
        else:
            p_aligned, r_aligned, lag, corr_score = align_reference(
                primary,
                reference,
                sr=sr,
                max_delay_ms=max_delay_ms,
            )
            info["lag_samples"] = lag
            info["corr_score"] = round(corr_score, 4)

            if corr_score < corr_threshold:
                info["fallback_reason"] = "low_correlation"
            else:
                nlms_out = nlms(
                    p_aligned,
                    r_aligned,
                    filter_length=filter_length,
                    mu=mu,
                )
                nlms_out = _match_length(nlms_out, target_len)

                # Safety guard against filter divergence or clipping blow-up
                if not np.all(np.isfinite(nlms_out)):
                    info["fallback_reason"] = "nlms_non_finite"
                elif _rms(nlms_out) > 1.5 * _rms(p_aligned):
                    info["fallback_reason"] = "nlms_energy_blowup"
                else:
                    stage_input = nlms_out
                    info["mode"] = "hybrid_nlms_rnnoise"
                    info["nlms_used"] = True

    enhanced = rnnoise_fn(stage_input)
    enhanced = np.asarray(enhanced, dtype=np.float32)
    if enhanced.size == 0:
        raise ValueError("RNNoise returned empty audio.")

    enhanced = _match_length(enhanced, target_len)
    enhanced = np.clip(enhanced, -1.0, 1.0)

    if return_info:
        return enhanced, info
    return enhanced