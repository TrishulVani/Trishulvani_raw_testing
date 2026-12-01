import os
import soundfile as sf

from audio_utils import load_audio, mix_at_snr, snr_db, SR
from nlms import nlms

# Select input files
speech_path = "data/speech/61-70968-0035.flac"
noise_path = "data/noise/ch01.wav"

# Load audio
speech = load_audio(speech_path)
noise = load_audio(noise_path)

# Create noisy audio at 5 dB SNR
noisy, reference = mix_at_snr(speech, noise, 5)
os.makedirs("results", exist_ok=True)
sf.write("results/noisy.wav", noisy, SR)

# Apply NLMS
enhanced = nlms(noisy, reference, filter_length=128, mu=0.001)

# Measure performance
before = snr_db(speech, noisy)
after = snr_db(speech, enhanced)

print("\n----- TRISHUL VANI NLMS RESULTS -----")
print(f"Input SNR:  {before:.2f} dB")
print(f"Output SNR: {after:.2f} dB")
print(f"Improvement: {after-before:.2f} dB")

# Save enhanced audio
os.makedirs("results/nlms", exist_ok=True)

sf.write("results/nlms/enhanced.wav", enhanced, SR)

print("\nEnhanced audio saved successfully!")