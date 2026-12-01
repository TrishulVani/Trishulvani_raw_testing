import os
import soundfile as sf

from audio_utils import load_audio, mix_at_snr, snr_db, SR
from hybrid_controller import hybrid_process
from rnnoise_adapter import rnnoise_process

speech_path = "data/speech/61-70968-0035.flac"
noise_path = "data/noise/ch01.wav"

speech = load_audio(speech_path)
noise = load_audio(noise_path)

noisy, reference = mix_at_snr(speech, noise, 5)

enhanced = hybrid_process(
    noisy,
    reference,
    rnnoise_process
)

n = min(len(speech), len(noisy), len(enhanced))

input_snr = snr_db(speech[:n], noisy[:n])
output_snr = snr_db(speech[:n], enhanced[:n])

os.makedirs("results/hybrid", exist_ok=True)

sf.write("results/hybrid/enhanced.wav", enhanced[:n], SR)

print("\n--- HYBRID RESULTS ---")
print(f"Input SNR:  {input_snr:.2f} dB")
print(f"Output SNR: {output_snr:.2f} dB")
print(f"Improvement: {output_snr - input_snr:.2f} dB")
print("Enhanced audio saved successfully!")