import sounddevice as sd
import soundfile as sf
import os

SAMPLE_RATE = 16000
DURATION = 15

print("Recording will start in 3 seconds...")
sd.sleep(3000)

print("Recording... Speak normally.")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

os.makedirs("data/real_recordings", exist_ok=True)

sf.write(
    "data/real_recordings/laptop_recording.wav",
    audio,
    SAMPLE_RATE
)

print("Recording saved successfully!")