import numpy as np

def nlms(primary, reference, filter_length=128, mu=0.1,
         freeze_mask=None):

    primary = np.asarray(primary, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    n = min(len(primary), len(reference))
    primary = primary[:n]
    reference = reference[:n]

    weights = np.zeros(filter_length)
    buffer = np.zeros(filter_length)
    output = np.zeros(n)

    epsilon = 1e-8

    if freeze_mask is None:
        freeze_mask = np.zeros(n, dtype=bool)

    for i in range(n):

        buffer[1:] = buffer[:-1]
        buffer[0] = reference[i]

        estimated_noise = np.dot(weights, buffer)

        error = primary[i] - estimated_noise

        output[i] = error

        norm = np.dot(buffer, buffer) + epsilon

        # Freeze adaptation during impulses
        if not freeze_mask[i]:
            weights += (mu / norm) * error * buffer

    return output.astype(np.float32)