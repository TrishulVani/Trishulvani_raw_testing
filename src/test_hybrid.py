import os
import time
import soundfile as sf

from audio_utils import load_audio, mix_at_snr, SR
from alignment import align_reference
from nlms import nlms
from rnnoise_adapter import rnnoise_process
from hybrid_controller import hybrid_process
from metrics import score_all

# --- Test configuration ---
SPEECH_PATH = "data/speech/61-70968-0035.flac"
NOISE_PATH = "data/noise/ch01.wav"
INPUT_SNR_DB = 5
FILTER_LENGTH = 128
MU = 0.01
CORR_THRESHOLD = 0.25
OUT_DIR = "results/hybrid"


def format_score(val):
    return "n/a" if val is None else f"{val:.3f}"


def main():
    speech = load_audio(SPEECH_PATH, sr=SR)
    noise = load_audio(NOISE_PATH, sr=SR)
    noisy, reference = mix_at_snr(speech, noise, INPUT_SNR_DB)

    # 1. NLMS-only (with alignment for a fair comparison)
    t0 = time.perf_counter()
    p_aligned, r_aligned, lag, corr_score = align_reference(noisy, reference, sr=SR)
    nlms_only = nlms(p_aligned, r_aligned, filter_length=FILTER_LENGTH, mu=MU)
    t_nlms = time.perf_counter() - t0

    # 2. RNNoise-only
    t0 = time.perf_counter()
    rnnoise_only = rnnoise_process(noisy)
    t_rnnoise = time.perf_counter() - t0

    # 3. Hybrid (gated NLMS -> RNNoise)
    t0 = time.perf_counter()
    hybrid_out, info = hybrid_process(
        noisy,
        reference,
        rnnoise_process,
        sr=SR,
        filter_length=FILTER_LENGTH,
        mu=MU,
        corr_threshold=CORR_THRESHOLD,
        return_info=True,
    )
    t_hybrid = time.perf_counter() - t0

    # Match length across all outputs for fair scoring
    n = min(len(speech), len(noisy), len(nlms_only), len(rnnoise_only), len(hybrid_out))
    clean = speech[:n]

    cases = [
        ("RAW", noisy[:n], 0.0),
        ("NLMS-only", nlms_only[:n], t_nlms),
        ("RNNoise-only", rnnoise_only[:n], t_rnnoise),
        ("Hybrid", hybrid_out[:n], t_hybrid),
    ]

    os.makedirs(OUT_DIR, exist_ok=True)
    sf.write(os.path.join(OUT_DIR, "raw.wav"), noisy[:n], SR)
    sf.write(os.path.join(OUT_DIR, "nlms_only.wav"), nlms_only[:n], SR)
    sf.write(os.path.join(OUT_DIR, "rnnoise_only.wav"), rnnoise_only[:n], SR)
    sf.write(os.path.join(OUT_DIR, "enhanced.wav"), hybrid_out[:n], SR)

    print(f"\n=== TRISHUL VANI BENCHMARK (Synthetic, Input SNR = {INPUT_SNR_DB} dB) ===")
    print(f"Hybrid info: {info}")
    print(f"{'Method':<14} {'Lag':>6} {'SNR (dB)':>10} {'STOI':>8} {'PESQ':>8} {'Time (s)':>10}")
    print("-" * 62)
    for name, sig, elapsed in cases:
        clean_aligned, sig_aligned, out_lag, _ = align_reference(clean, sig, sr=SR)
        scores = score_all(clean_aligned, sig_aligned, sr=SR)
        print(
            f"{name:<14} {out_lag:>6} {scores['SNR_dB']:>10.2f} "
            f"{format_score(scores['STOI']):>8} "
            f"{format_score(scores['PESQ']):>8} "
            f"{elapsed:>10.2f}"
        )

    print(f"\nSaved WAV files to: {OUT_DIR}/")


if __name__ == "__main__":
    main()