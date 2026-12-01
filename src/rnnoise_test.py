import os
import time
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import correlate
from pyrnnoise import RNNoise
from audio_utils import load_audio, snr_db, SR

# Input files
noisy_path = "results/noisy.wav"
clean_path = "data/speech/61-70968-0035.flac"

# Load audio
noisy = load_audio(noisy_path)
clean = load_audio(clean_path)

# RNNoise requires 48 kHz audio
noisy_48k = librosa.resample(
    noisy, orig_sr=SR, target_sr=48000
)

# Save temporary 48 kHz input
sf.write("results/noisy_48k.wav", noisy_48k, 48000)

# Apply RNNoise
denoiser = RNNoise(sample_rate=48000)

start = time.perf_counter()

for speech_prob in denoiser.denoise_wav(
    "results/noisy_48k.wav",
    "results/enhanced_48k.wav"
):
    pass

processing_time = time.perf_counter() - start

# Load enhanced audio
enhanced, _ = librosa.load(
    "results/enhanced_48k.wav",
    sr=SR,
    mono=True
)

# Match lengths
# Align enhanced audio with clean reference
correlation = correlate(enhanced, clean, mode="full", method="fft")
lag = np.argmax(correlation) - (len(clean) - 1)

if lag > 0:
    enhanced = enhanced[lag:]
    clean = clean[:len(enhanced)]
elif lag < 0:
    clean = clean[-lag:]
    enhanced = enhanced[:len(clean)]

# Match lengths
n = min(len(clean), len(noisy), len(enhanced))

clean = clean[:n]
noisy = noisy[:n]
enhanced = enhanced[:n]

# Measure performance
before = snr_db(clean, noisy)
after = snr_db(clean, enhanced)

# Save output
os.makedirs("results/rnnoise", exist_ok=True)

sf.write(
    "results/rnnoise/enhanced.wav",
    enhanced,
    SR
)

print("\n----- TRISHUL VANI RNNOISE RESULTS -----")
print(f"Input SNR:  {before:.2f} dB")
print(f"Output SNR: {after:.2f} dB")
print(f"Improvement: {after-before:.2f} dB")
print(f"Processing time: {processing_time:.2f} seconds")

print("\nRNNoise processing completed!")