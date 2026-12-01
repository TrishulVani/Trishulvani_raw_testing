from pathlib import Path
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from math import gcd

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "data" / "defence_raw"
DESTINATION = ROOT / "data" / "noise"

DESTINATION.mkdir(parents=True, exist_ok=True)

files = list(SOURCE.rglob("*.wav"))

if not files:
    raise SystemExit("No WAV files found. Check the defence_raw folder.")

for path in files:
    audio, sr = sf.read(path, dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sr != 16000:
        common = gcd(sr, 16000)
        audio = resample_poly(
            audio, 16000 // common, sr // common
        )

    audio = np.clip(audio, -1.0, 1.0)

    output = DESTINATION / f"{path.stem}.wav"
    sf.write(output, audio, 16000)

    print(f"Prepared: {output.name}")

print("Defence noise preparation completed!")