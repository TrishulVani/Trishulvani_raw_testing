"""
Step 12: scoring functions for TRISHUL VANI.
Every function compares a PROCESSED signal against the known CLEAN signal.
Higher is better for all three scores.
"""
import numpy as np
from audio_utils import snr_db, SR


def _match_length(clean, processed):
    n = min(len(clean), len(processed))
    return clean[:n], processed[:n]


def stoi_score(clean, processed, sr=SR):
    """Speech intelligibility, 0 to 1 (target >= 0.85)."""
    try:
        from pystoi import stoi
    except ImportError:
        return None  # library not installed yet
    clean, processed = _match_length(clean, processed)
    return float(stoi(clean, processed, sr, extended=False))


def pesq_score(clean, processed, sr=SR):
    """Perceptual quality, roughly 1 (bad) to 4.5 (excellent)."""
    try:
        from pesq import pesq
    except ImportError:
        return None  # library not installed yet
    clean, processed = _match_length(clean, processed)
    try:
        return float(pesq(sr, clean, processed, "wb"))
    except Exception:
        return None  # PESQ can fail on very short or silent clips


def score_all(clean, processed, sr=SR):
    """Return all scores for one file as a dictionary."""
    clean, processed = _match_length(clean, processed)
    return {
        "SNR_dB": round(float(snr_db(clean, processed)), 2),
        "STOI": stoi_score(clean, processed, sr),
        "PESQ": pesq_score(clean, processed, sr),
    }
