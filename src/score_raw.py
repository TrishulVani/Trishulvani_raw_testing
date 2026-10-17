"""
score_raw.py - score the RAW (unprocessed) noisy files.

Reads results/testset_manifest.csv (made by make_testset.py), compares every
noisy file with its clean speech file, and saves:
  results/raw_scores.csv   one row per noisy file
  results/raw_summary.csv  average per SNR level  (your 'before' numbers)

Run from the project folder:   python src/score_raw.py
"""
import os
import pandas as pd
import soundfile as sf
from audio_utils import load_audio
from metrics import score_all

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "results", "testset_manifest.csv")
RESULTS_DIR = os.path.join(ROOT, "results")

if not os.path.exists(MANIFEST):
    raise SystemExit("results/testset_manifest.csv not found. Run make_testset.py first.")

manifest = pd.read_csv(MANIFEST)
clean_cache = {}          # load each clean speech file only once
rows = []

for i, r in manifest.iterrows():
    clean_path = os.path.join(ROOT, "data", "speech", r["speech"])
    noisy_path = os.path.join(ROOT, r["noisy_file"])
    if not os.path.exists(noisy_path):
        print("Missing noisy file, skipping:", noisy_path)
        continue

    if r["speech"] not in clean_cache:
        clean_cache[r["speech"]] = load_audio(clean_path)
    clean = clean_cache[r["speech"]]

    noisy, _ = sf.read(noisy_path, dtype="float32")
    scores = score_all(clean, noisy)
    scores.update({"method": "RAW", "speech": r["speech"],
                   "noise": r["noise"], "target_snr": r["target_snr"]})
    rows.append(scores)

    if (len(rows)) % 25 == 0:
        print(f"scored {len(rows)} of {len(manifest)} files...")

table = pd.DataFrame(rows)[["method", "speech", "noise", "target_snr",
                            "SNR_dB", "STOI", "PESQ"]]
table.to_csv(os.path.join(RESULTS_DIR, "raw_scores.csv"), index=False)

# average per SNR level (columns that are all empty, like PESQ without the
# library, are simply left out)
summary = (table.groupby("target_snr")[["SNR_dB", "STOI", "PESQ"]]
           .mean(numeric_only=True).round(3).dropna(axis=1, how="all"))
summary.insert(0, "files", table.groupby("target_snr").size())
summary.insert(0, "method", "RAW")
summary.to_csv(os.path.join(RESULTS_DIR, "raw_summary.csv"))

print("\nRAW summary (average over all files):")
print(summary.to_string())
print("\nSaved results/raw_scores.csv and results/raw_summary.csv")
