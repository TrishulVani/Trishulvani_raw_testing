"""
make_testset.py - build the noisy test set for TRISHUL VANI.

Uses ONLY the files that already exist in data/speech and data/noise,
mixes every speech file with every noise file at 0, 5 and 10 dB SNR,
saves the result in data/noisy, and checks the SNR of each saved file.

Run from the project folder:   python src/make_testset.py
(audio_utils.py is NOT changed; we import it as before.)
"""
import os
import csv
import numpy as np
import soundfile as sf
from audio_utils import load_audio, mix_at_snr, snr_db, power, SR

# ---------- settings ----------
SPEECH_FILES = [
    "61-70968-0010.flac", "61-70968-0014.flac", "61-70968-0027.flac",
    "61-70968-0035.flac", "61-70968-0043.flac", "61-70968-0049.flac",
    "61-70968-0054.flac",
]
NOISE_FILES = [f"ch{i:02d}.wav" for i in range(1, 17)]   # ch01.wav ... ch16.wav
SNR_LEVELS = [-10, -5, 0, 5, 10]
MAX_NOISE_SECONDS = 60      # keep only the first 60 s of each noise file
TOLERANCE_DB = 0.05         # allowed difference between target and measured SNR
# ------------------------------

# Paths are built from the location of this script, so it works no matter
# which folder you run it from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEECH_DIR = os.path.join(ROOT, "data", "speech")
NOISE_DIR = os.path.join(ROOT, "data", "noise")
OUT_DIR = os.path.join(ROOT, "data", "noisy")
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def check_inputs():
    """Stop early, with a clear message, if any listed file is missing."""
    missing = [p for p in
               [os.path.join(SPEECH_DIR, f) for f in SPEECH_FILES] +
               [os.path.join(NOISE_DIR, f) for f in NOISE_FILES]
               if not os.path.exists(p)]
    if missing:
        print("These files were not found:")
        for p in missing:
            print("  ", p)
        raise SystemExit("Fix the names in the settings block, then run again.")


def main():
    check_inputs()

    # Load every file once (loading is the slow part).
    speech = {f: load_audio(os.path.join(SPEECH_DIR, f)) for f in SPEECH_FILES}
    noise = {}
    for f in NOISE_FILES:
        x = load_audio(os.path.join(NOISE_DIR, f))
        noise[f] = x[: SR * MAX_NOISE_SECONDS]
        if power(noise[f]) < 1e-9:
            print("WARNING: noise file looks silent:", f)

    rows, bad = [], 0
    total = len(SPEECH_FILES) * len(NOISE_FILES) * len(SNR_LEVELS)

    for sf_name, s in speech.items():
        for nf_name, n in noise.items():
            if power(n) < 1e-9:
                continue                      # skip silent noise files
            for target in SNR_LEVELS:
                noisy, _ = mix_at_snr(s, n, target)

                out_name = (f"{os.path.splitext(sf_name)[0]}__"
                            f"{os.path.splitext(nf_name)[0]}__{target}dB.wav")
                out_path = os.path.join(OUT_DIR, out_name)

                # FLOAT subtype: no clipping, so the saved file keeps the exact SNR
                sf.write(out_path, noisy, SR, subtype="FLOAT")

                # verify using the file we just saved, not the in-memory copy
                saved, sr_back = sf.read(out_path, dtype="float32")
                measured = float(snr_db(s, saved))
                ok = abs(measured - target) <= TOLERANCE_DB and sr_back == SR
                peak = float(np.max(np.abs(saved)))
                if not ok:
                    bad += 1
                    print(f"MISMATCH {out_name}: target {target}, measured {measured:.3f}")
                # if peak > 1.0:
                #     print(f"note: {out_name} peaks above 1.0 ({peak:.2f}); lower your player volume")

                rows.append({
                    "speech": sf_name, "noise": nf_name, "target_snr": target,
                    "measured_snr": round(measured, 3), "ok": ok,
                    "noisy_file": os.path.join("data", "noisy", out_name),
                })

    manifest = os.path.join(RESULTS_DIR, "testset_manifest.csv")
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nCreated {len(rows)} of {total} files in data/noisy/")
    print(f"SNR check: {len(rows) - bad} OK, {bad} outside +/-{TOLERANCE_DB} dB")
    print("Manifest saved to results/testset_manifest.csv")


if __name__ == "__main__":
    main()
