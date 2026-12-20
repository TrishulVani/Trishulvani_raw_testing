import os
from audio_utils import load_audio, mix_at_snr, SR
from alignment import align_reference
from nlms import nlms
from rnnoise_adapter import rnnoise_process
from hybrid_controller import hybrid_process
from metrics import score_all

SPEECH_PATH = "data/speech/61-70968-0035.flac"
NOISE_FILES = [
    "battlefield_distant_loop_01.wav",
    "helicopter_pass_01.wav",
    "bullet_flyby_01.wav",
    "assault_rifle_burst_01.wav",
    "grenade_explosion_01.wav",
    "mortar_impact_01.wav",
]
SNR_LEVELS = [-5, 0, 5]
FILTER_LENGTH = 128
MU = 0.01
CORR_THRESHOLD = 0.25


def fmt(val):
    return "n/a" if val is None else f"{val:.3f}"


def main():
    speech = load_audio(SPEECH_PATH, sr=SR)

    print(f"{'Noise':<32} {'InSNR':>6} {'Method':<13} {'SNR':>7} {'STOI':>7} {'Corr':>6} {'NLMS':>5}")
    print("-" * 82)

    for fname in NOISE_FILES:
        path = os.path.join("data", "noise", fname)
        if not os.path.exists(path):
            print(f"SKIP (not found): {path}")
            continue

        noise = load_audio(path, sr=SR)

        for in_snr in SNR_LEVELS:
            noisy, ref = mix_at_snr(speech, noise, in_snr)

            p_al, r_al, _, _ = align_reference(noisy, ref, sr=SR)
            nlms_out = nlms(p_al, r_al, filter_length=FILTER_LENGTH, mu=MU)
            rn_out = rnnoise_process(noisy)
            hyb_out, info = hybrid_process(
                noisy,
                ref,
                rnnoise_process,
                sr=SR,
                filter_length=FILTER_LENGTH,
                mu=MU,
                corr_threshold=CORR_THRESHOLD,
                return_info=True,
            )

            n = min(len(speech), len(noisy), len(nlms_out), len(rn_out), len(hyb_out))
            clean = speech[:n]

            cases = [
                ("RAW", noisy[:n]),
                ("NLMS-only", nlms_out[:n]),
                ("RNNoise-only", rn_out[:n]),
                ("Hybrid", hyb_out[:n]),
            ]

            for method, sig in cases:
                c_al, s_al, _, _ = align_reference(clean, sig, sr=SR)
                scores = score_all(c_al, s_al, sr=SR)
                corr_str = f"{info['corr_score']:.2f}" if method == "Hybrid" else "-"
                nlms_str = str(info["nlms_used"]) if method == "Hybrid" else "-"
                print(
                    f"{fname:<32} {in_snr:>5}dB {method:<13} "
                    f"{scores['SNR_dB']:>7.2f} {fmt(scores['STOI']):>7} "
                    f"{corr_str:>6} {nlms_str:>5}"
                )
            print("-" * 82)


if __name__ == "__main__":
    main()