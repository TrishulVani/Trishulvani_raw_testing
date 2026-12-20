import os
import time
import numpy as np
import sounddevice as sd
import soundfile as sf

from alignment import align_reference

SAMPLE_RATE = 16000
DEFAULT_DURATION = 10
OUT_DIR = "data/real_recordings"


def list_input_devices():
    print("\n=== AVAILABLE INPUT DEVICES ===")
    devices = sd.query_devices()
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            print(f"[{idx:>2}] {dev['name']}  (inputs: {dev['max_input_channels']})")
    print()


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def check_channel(name, sig):
    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    level = rms(sig)
    clipped = int(np.sum(np.abs(sig) >= 0.99))

    status = "OK"
    if sig.size == 0 or level < 1e-4:
        status = "WARNING: silent or disconnected mic"
    elif clipped > 0:
        status = f"WARNING: clipping detected ({clipped} samples)"

    print(f"  {name:<10} | peak={peak:.3f} | rms={level:.4f} | {status}")


def record_dual(primary_id, ref_id, duration=DEFAULT_DURATION, sr=SAMPLE_RATE):
    p_chunks = []
    r_chunks = []

    def p_callback(indata, frames, time_info, status):
        if status:
            print(f"[Primary stream status]: {status}")
        p_chunks.append(indata[:, 0].copy())

    def r_callback(indata, frames, time_info, status):
        if status:
            print(f"[Reference stream status]: {status}")
        r_chunks.append(indata[:, 0].copy())

    print(f"\nRecording starts in 3 seconds ({duration}s @ {sr} Hz)...")
    time.sleep(3)
    print("RECORDING NOW — speak into PRIMARY mic while noise plays...")

    with sd.InputStream(
        device=primary_id, samplerate=sr, channels=1, dtype="float32", callback=p_callback
    ), sd.InputStream(
        device=ref_id, samplerate=sr, channels=1, dtype="float32", callback=r_callback
    ):
        sd.sleep(int(duration * 1000))

    print("Recording finished.\n")

    primary = np.concatenate(p_chunks) if p_chunks else np.array([], dtype=np.float32)
    reference = np.concatenate(r_chunks) if r_chunks else np.array([], dtype=np.float32)

    n = min(len(primary), len(reference))
    primary = primary[:n] - float(np.mean(primary[:n])) if n else primary
    reference = reference[:n] - float(np.mean(reference[:n])) if n else reference

    return primary.astype(np.float32), reference.astype(np.float32)


def main():
    list_input_devices()

    primary_id = int(input("Enter PRIMARY mic device ID (mouth mic): ").strip())
    ref_id = int(input("Enter REFERENCE mic device ID (noise mic): ").strip())
    dur_text = input(f"Duration in seconds [{DEFAULT_DURATION}]: ").strip()
    duration = int(dur_text) if dur_text else DEFAULT_DURATION

    primary, reference = record_dual(primary_id, ref_id, duration=duration)

    print("=== CHANNEL HEALTH CHECK ===")
    check_channel("Primary", primary)
    check_channel("Reference", reference)

    if len(primary) > 0 and len(reference) > 0:
        _, _, lag, corr_score = align_reference(primary, reference, sr=SAMPLE_RATE)
        print(f"\nAlignment lag : {lag} samples ({lag / SAMPLE_RATE * 1000:.2f} ms)")
        print(f"Correlation   : {corr_score:.4f}")
        if corr_score < 0.25:
            print("Note: Low correlation — check mic placement, distance, and background noise.")

    os.makedirs(OUT_DIR, exist_ok=True)
    p_path = os.path.join(OUT_DIR, "primary.wav")
    r_path = os.path.join(OUT_DIR, "reference.wav")
    sf.write(p_path, primary, SAMPLE_RATE)
    sf.write(r_path, reference, SAMPLE_RATE)

    print(f"\nSaved:\n  {p_path}\n  {r_path}")


if __name__ == "__main__":
    main()