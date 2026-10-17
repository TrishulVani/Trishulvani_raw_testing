"""
Step 1 starter for TRISHUL VANI pipeline.
Run this file directly to self-test:  python src/audio_utils.py
"""
import numpy as np

SR = 16000  # we use 16 kHz mono everywhere


def load_audio(path, sr=SR):
    """Load a wav file as mono float32 at 16 kHz."""
    import librosa  # imported here so the self-test works without it
    x, _ = librosa.load(path, sr=sr, mono=True)
    return x.astype(np.float32)


def save_audio(path, x, sr=SR):
    import soundfile as sf
    sf.write(path, x, sr)


def power(x):
    return float(np.mean(x ** 2)) + 1e-12


def mix_at_snr(speech, noise, snr_db):
    """Return speech + scaled noise so that speech/noise power ratio = snr_db."""
    # make noise the same length as speech (repeat or cut)
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
    noise = noise[: len(speech)]

    # scale noise: SNR = 10*log10(Ps / Pn)
    target_pn = power(speech) / (10 ** (snr_db / 10))
    noise_scaled = noise * np.sqrt(target_pn / power(noise))
    return speech + noise_scaled, noise_scaled


def snr_db(clean, processed):
    """SNR of 'processed' against the known clean signal (higher = better)."""
    n = min(len(clean), len(processed))
    clean, processed = clean[:n], processed[:n]
    return 10 * np.log10(power(clean) / power(processed - clean))


if __name__ == "__main__":
    # Self-test with fake signals (no files needed)
    t = np.arange(SR * 2) / SR
    fake_speech = 0.3 * np.sin(2 * np.pi * 200 * t)          # stand-in for speech
    fake_noise = np.random.randn(SR * 2).astype(np.float32)  # stand-in for noise

    for target in (0, 5, 10):
        noisy, _ = mix_at_snr(fake_speech, fake_noise, target)
        print(f"target {target:>2} dB  ->  measured {snr_db(fake_speech, noisy):.2f} dB")
