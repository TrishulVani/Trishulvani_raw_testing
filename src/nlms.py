import numpy as np


def nlms(
    primary,
    reference,
    filter_length=128,
    mu=0.01,
    epsilon=1e-3,
    leak=0.9999,
    max_weight=2.0,
):
    """
    Leaky, regularized NLMS adaptive filter with impulse stability guards.

    Improvements over basic NLMS:
    - Larger epsilon (1e-3) prevents step blow-up during quiet gaps before impulses.
    - Leakage factor (0.9999) prevents unbounded weight drift.
    - Weight & output clamping prevent divergence on gunfire/explosions.
    """
    primary = np.asarray(primary, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    n = min(len(primary), len(reference))
    if n == 0:
        return np.array([], dtype=np.float32)

    primary = primary[:n]
    reference = reference[:n]

    weights = np.zeros(filter_length, dtype=np.float64)
    buffer = np.zeros(filter_length, dtype=np.float64)
    output = np.zeros(n, dtype=np.float64)

    for i in range(n):
        buffer[1:] = buffer[:-1]
        buffer[0] = reference[i]

        estimated_noise = np.dot(weights, buffer)
        error = primary[i] - estimated_noise

        # Clamp error used for the weight update to dampen sudden impulse spikes
        error_update = np.clip(error, -1.0, 1.0)

        output[i] = error

        norm = np.dot(buffer, buffer) + epsilon
        weights = leak * weights + (mu / norm) * error_update * buffer
        weights = np.clip(weights, -max_weight, max_weight)

    return np.clip(output, -1.0, 1.0).astype(np.float32)