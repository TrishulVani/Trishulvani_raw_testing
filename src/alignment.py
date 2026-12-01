import numpy as np
from scipy.signal import correlate, correlation_lags

def align_reference(primary, reference):

    primary = np.asarray(primary)
    reference = np.asarray(reference)

    n = min(len(primary), len(reference))

    primary = primary[:n]
    reference = reference[:n]

    corr = correlate(primary, reference, mode="full", method="fft")

    lags = correlation_lags(
        len(primary),
        len(reference),
        mode="full"
    )

    lag = lags[np.argmax(corr)]

    if lag > 0:
        reference = np.concatenate((
            np.zeros(lag),
            reference[:-lag]
        ))

    elif lag < 0:
        reference = np.concatenate((
            reference[-lag:],
            np.zeros(-lag)
        ))

    return primary, reference, lag