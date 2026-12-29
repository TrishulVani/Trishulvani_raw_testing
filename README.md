<!-- Header styling inspired by the project's overview repository. -->
<div align="center">

# TRISHUL VANI

### Speech enhancement experiments for noisy audio

A Python prototype for exploring noise mixing, adaptive filtering, RNNoise, and microphone capture through a visual dashboard and command-line experiments.

[Open the project](https://github.com/TrishulVani/Trishulvani_raw_testing) · [Dashboard](#launch-the-dashboard) · [Experiments](#run-the-command-line-experiments)

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Audio](https://img.shields.io/badge/Audio-16%20kHz%20mono-117C83)
![Interface](https://img.shields.io/badge/Interface-Tkinter-18324B)

</div>

---

## What it does

TRISHUL VANI is a speech-enhancement prototype for inspecting how noisy speech changes after processing. It includes:

- A desktop dashboard to choose speech, noise, and an input SNR setting, then listen to and inspect the original, noisy, and enhanced audio.
- Audio utilities that load mono audio at 16 kHz and create controlled speech-plus-noise mixtures.
- An NLMS adaptive filter and a reference-gated hybrid path that can apply NLMS before RNNoise when the reference microphone signal is usable.
- Command-line scripts for simulated benchmarks and microphone recording experiments.
- A collection of noise WAV files in `data/noise/`, including short impulsive effects and longer channel recordings.

> **Prototype scope:** this repository is for software experiments and demonstrations. Its prepared sound effects are not measurements of real blast or battlefield conditions. Results from synthetic mixtures should be reported as synthetic test results.

## Dashboard preview

The dashboard presents waveforms and spectrograms for the speech, selected noise, noisy mixture, and filtered output. It also provides playback controls and displays SNR and processing information.

When the dashboard runs successfully, it saves the filtered audio to:

```text
results/dashboard/filtered_speech.wav
```

## Launch the dashboard

Run these commands from the repository root.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy soundfile librosa matplotlib pyrnnoise sounddevice scipy
python trishul_vani_dashboard.py
```

If PowerShell blocks activation, use the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy soundfile librosa matplotlib pyrnnoise sounddevice scipy
.\.venv\Scripts\python.exe trishul_vani_dashboard.py
```

The dashboard expects speech files under `data/speech/` and WAV noise files under `data/noise/`. If either folder is empty or missing, add the project audio assets before launching. Tkinter is included with many standard Python installations; if the application reports that Tkinter is unavailable, install a Python build that includes Tk support.

## Run the command-line experiments

Run scripts from the repository root so their relative data and output paths resolve correctly.

```powershell
# Compare raw, NLMS-only, RNNoise-only, and hybrid outputs on a synthetic mixture
python src/test_hybrid.py

# Test NLMS on a controlled speech/noise mixture
python src/test_nlms.py

# Build the configured synthetic test set
python src/make_testset.py

# List microphone input devices, then record from two selected input devices
python src/record_dual_usb.py
```

The dual-microphone recorder prints device IDs, channel health (peak and RMS), alignment lag, and correlation, then saves:

- `data/real_recordings/primary.wav`
- `data/real_recordings/reference.wav`

Use two separate input devices that your computer and audio driver can open at the same time. Headphones used only for playback do not automatically act as microphone inputs. Device IDs vary between computers; select them from the list printed by the recorder.

The separate `src/record_laptop.py` script records a single input. `src/test_real_audio.py` enhances the single-microphone file at `data/real_recordings/laptop_recording.wav`; it does not calculate objective SNR improvement because a clean reference recording is not available.

## How the processing is evaluated

The main audio pipeline uses 16 kHz mono signals. In synthetic tests, speech and noise are mixed at a chosen SNR. The hybrid path aligns the reference signal, checks its correlation, applies NLMS when the reference passes the gate, and then runs RNNoise. If the reference signal is missing or unsuitable, the hybrid path falls back to RNNoise.

SNR, STOI, and PESQ values are meaningful as objective comparisons when a corresponding clean speech signal is available and the alignment and metric assumptions are appropriate. The synthetic test scripts have a clean speech reference; a live recording without clean speech should be assessed with listening and signal diagnostics, not presented as a measured SNR improvement.

The dashboard's selected input SNR is the controlled mixture setting. It does not establish real-world noise exposure or operational performance.

## Repository map

| Path | Purpose |
| --- | --- |
| `trishul_vani_dashboard.py` | Tkinter dashboard for listening to and visualizing the processing stages |
| `src/audio_utils.py` | Audio loading, controlled SNR mixing, and SNR calculation |
| `src/nlms.py` | NLMS adaptive noise-filter implementation |
| `src/alignment.py` | Reference alignment and correlation helpers |
| `src/hybrid_controller.py` | Reference gate, optional NLMS stage, and RNNoise fallback |
| `src/rnnoise_adapter.py` | RNNoise adapter for the 16 kHz project pipeline |
| `src/test_hybrid.py` | Synthetic comparison of raw, NLMS, RNNoise, and hybrid processing |
| `src/test_nlms.py` | NLMS experiment with controlled speech/noise mixture |
| `src/record_dual_usb.py` | Dual-input recording and microphone diagnostics |
| `src/record_laptop.py` | Single-input recording |
| `src/prepare_defence_noise.py` | Resamples source WAV files into the project noise format |
| `data/speech/` | Speech files used by the dashboard and experiments |
| `data/noise/` | WAV noise files used by the dashboard and experiments |
| `results/` | Generated audio, tables, and experiment outputs |

## Noise assets and attribution

The prepared samples in `data/noise/` are inputs for software testing and demonstrations. Before redistributing or reusing source effects, review the terms supplied with the source collection, including `data/defence_raw/Military_Free_40/README_LICENSE.txt`. Keep attribution and license requirements with any assets you share.

## Current limitations

- The dashboard's selectable noise is file-based; it does not capture and process two live microphones inside the dashboard.
- The dual-microphone recording script is a separate command-line workflow and depends on the available audio devices and drivers.
- A reference microphone can help adaptive filtering only when its signal is suitable and sufficiently correlated with the noise in the primary microphone.
- Synthetic scores do not demonstrate performance in field conditions. Validate with documented recordings, controlled setups, and appropriate safety procedures before making broader claims.

## Acknowledgements

This prototype brings together Python audio tooling, adaptive filtering experiments, and the RNNoise speech-denoising library. See the relevant package and source-asset licenses before redistribution.

<div align="center">

**TRISHUL VANI · Audio enhancement research prototype**

</div>
