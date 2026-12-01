import numpy as np


def hybrid_process(primary, reference, rnnoise_fn):
    """
    Single-channel fallback for military-noise testing.

    RNNoise handles speech enhancement when a reliable,
    synchronized second-microphone reference is unavailable.
    """

    primary = np.asarray(primary, dtype=np.float32)

    if primary.size == 0:
        raise ValueError("Input audio is empty.")

    print("TRISHUL VANI: Using RNNoise speech enhancement")

    enhanced = rnnoise_fn(primary)

    enhanced = np.asarray(enhanced, dtype=np.float32)

    if enhanced.size == 0:
        raise ValueError("RNNoise returned empty audio.")

    # Match output length to input length.
    if len(enhanced) > len(primary):
        enhanced = enhanced[:len(primary)]
    elif len(enhanced) < len(primary):
        enhanced = np.pad(
            enhanced,
            (0, len(primary) - len(enhanced))
        )

    # Prevent clipping.
    enhanced = np.clip(enhanced, -1.0, 1.0)

    return enhanced