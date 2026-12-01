import os
import soundfile as sf
from rnnoise_adapter import rnnoise_process

input_path = "data/real_recordings/laptop_recording.wav"
output_path = "results/real_audio/enhanced.wav"

# Load original recording
audio, sr = sf.read(input_path)

if audio.ndim > 1:
    audio = audio.mean(axis=1)

if sr != 16000:
    raise ValueError("Recording must be 16000 Hz")

print("Processing real microphone recording...")

# Apply RNNoise
enhanced = rnnoise_process(audio)

# Save enhanced recording
os.makedirs("results/real_audio", exist_ok=True)

sf.write(output_path, enhanced, sr)

print("Real audio enhancement completed!")
print("Original:", input_path)
print("Enhanced:", output_path)