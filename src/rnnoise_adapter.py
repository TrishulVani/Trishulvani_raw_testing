import numpy as np
import librosa
from pyrnnoise import RNNoise


def rnnoise_process(audio):

    audio = np.asarray(audio, dtype=np.float32)

    # Convert 16 kHz to 48 kHz
    audio_48k = librosa.resample(
        audio,
        orig_sr=16000,
        target_sr=48000
    )

    # Convert to int16 PCM
    audio_int16 = np.clip(
        audio_48k * 32767,
        -32768,
        32767
    ).astype(np.int16)

    # Initialize RNNoise
    denoiser = RNNoise(sample_rate=48000)

    # Process audio
    frames = []

    for speech_prob, enhanced_frame in denoiser.denoise_chunk(
        audio_int16[np.newaxis, :],
        partial=True
    ):
        frames.append(np.asarray(enhanced_frame).reshape(-1))

    if not frames:
        return np.zeros_like(audio)

    enhanced = np.concatenate(frames)

    # Convert back to float32
    enhanced = enhanced.astype(np.float32) / 32768.0

    # Resample back to 16 kHz
    enhanced = librosa.resample(
        enhanced,
        orig_sr=48000,
        target_sr=16000
    )

    return enhanced[:len(audio)].astype(np.float32)