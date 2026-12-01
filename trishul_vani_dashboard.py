from __future__ import annotations

import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import soundfile as sf

# Project paths
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

DATA = ROOT / "data"
SPEECH_DIR = DATA / "speech"
NOISE_DIR = DATA / "noise"

RESULT_DIR = ROOT / "results" / "dashboard"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Existing project processing modules
from audio_utils import load_audio, mix_at_snr, snr_db, SR
from hybrid_controller import hybrid_process
from rnnoise_adapter import rnnoise_process


class TrishulVaniDashboard:

    def __init__(self, root):

        self.root = root
        self.root.title("TRISHUL VANI | Speech Enhancement Dashboard")
        self.root.geometry("1250x950")
        self.root.minsize(950, 700)

        self.speech_files = sorted(
            list(SPEECH_DIR.glob("*.flac")) +
            list(SPEECH_DIR.glob("*.wav"))
        )

        self.noise_files = sorted(
            list(NOISE_DIR.glob("*.wav"))
        )

        self.speakers = [p.stem for p in self.speech_files]
        self.channels = [p.stem for p in self.noise_files]

        self.speaker_map = {
            p.stem: p for p in self.speech_files
        }

        self.noise_map = {
            p.stem: p for p in self.noise_files
        }

        self.speaker_var = tk.StringVar(
            value=self.speakers[0] if self.speakers else ""
        )

        self.channel_var = tk.StringVar(
            value=self.channels[0] if self.channels else ""
        )

        self.snr_var = tk.StringVar(value="5")

        self.current_audio = {}

        self.build_ui()

    # ---------------- UI ----------------

    def build_ui(self):

        header = ttk.Label(
            self.root,
            text="TRISHUL VANI",
            font=("Segoe UI", 23, "bold")
        )
        header.pack(pady=(12, 2))

        subtitle = ttk.Label(
            self.root,
            text="Adaptive Noise Cancellation and Speech Enhancement",
            font=("Segoe UI", 11)
        )
        subtitle.pack(pady=(0, 12))

        controls = ttk.LabelFrame(
            self.root,
            text="Simulation Configuration",
            padding=12
        )
        controls.pack(fill="x", padx=15, pady=5)

        ttk.Label(controls, text="Speaker").grid(
            row=0, column=0, padx=5
        )

        ttk.Combobox(
            controls,
            textvariable=self.speaker_var,
            values=self.speakers,
            state="readonly",
            width=25
        ).grid(row=0, column=1, padx=5)

        ttk.Label(controls, text="Noise Channel").grid(
            row=0, column=2, padx=5
        )

        ttk.Combobox(
            controls,
            textvariable=self.channel_var,
            values=self.channels,
            state="readonly",
            width=15
        ).grid(row=0, column=3, padx=5)

        ttk.Label(controls, text="Input SNR (dB)").grid(
            row=0, column=4, padx=5
        )

        ttk.Combobox(
            controls,
            textvariable=self.snr_var,
            values=["-5", "0", "5", "10"],
            state="readonly",
            width=8
        ).grid(row=0, column=5, padx=5)

        ttk.Button(
            controls,
            text="RUN TRISHUL VANI",
            command=self.run_simulation
        ).grid(row=1, column=0, columnspan=3, pady=12)

        # Playback buttons
        playback = ttk.LabelFrame(
            self.root,
            text="Audio Playback",
            padding=10
        )
        playback.pack(fill="x", padx=15, pady=5)

        buttons = [
            ("Play Original Speech", "speech"),
            ("Play Noisy Audio", "noisy"),
            ("Play Filtered Speech", "filtered")
        ]

        for label, key in buttons:
            ttk.Button(
                playback,
                text=label,
                command=lambda k=key: self.play_audio(k)
            ).pack(side="left", padx=10)

        self.status_var = tk.StringVar(
            value="Ready for simulation"
        )

        ttk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Segoe UI", 10, "bold")
        ).pack(pady=5)

        # Metrics
        metrics = ttk.LabelFrame(
            self.root,
            text="Processing Results",
            padding=10
        )
        metrics.pack(fill="x", padx=15, pady=5)

        self.input_snr_label = ttk.Label(
            metrics,
            text="Input SNR: --"
        )
        self.input_snr_label.pack(side="left", padx=20)

        self.output_snr_label = ttk.Label(
            metrics,
            text="Output SNR: --"
        )
        self.output_snr_label.pack(side="left", padx=20)

        self.improvement_label = ttk.Label(
            metrics,
            text="Improvement: --"
        )
        self.improvement_label.pack(side="left", padx=20)

        self.time_label = ttk.Label(
            metrics,
            text="Processing Time: --"
        )
        self.time_label.pack(side="left", padx=20)

        # Visualization
        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=8
        )

        self.fig, self.axes = plt.subplots(
            4,
            2,
            figsize=(12, 11),
            layout="constrained"
        )

        self.canvas = FigureCanvasTkAgg(
            self.fig,
            master=plot_frame
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        self.canvas.draw()

        ttk.Label(
            self.root,
            text="TRISHUL VANI | Hybrid Speech Enhancement Simulation",
            font=("Segoe UI", 9, "italic")
        ).pack(pady=5)

    # ---------------- AUDIO PROCESSING ----------------

    def run_simulation(self):

        try:

            speaker = self.speaker_var.get()
            channel = self.channel_var.get()

            if not speaker or not channel:
                raise ValueError("Select a speaker and noise channel.")

            speech_path = self.speaker_map[speaker]
            noise_path = self.noise_map[channel]

            self.status_var.set("Loading audio...")
            self.root.update_idletasks()

            speech = load_audio(speech_path)
            noise = load_audio(noise_path)

            speech = np.asarray(speech, dtype=np.float32)
            noise = np.asarray(noise, dtype=np.float32)

            # Generate noisy audio and reference noise
            selected_snr = float(self.snr_var.get())

            noisy, reference = mix_at_snr(
                speech,
                noise,
                selected_snr
            )

            self.status_var.set("Running hybrid enhancement...")
            self.root.update_idletasks()

            start = time.perf_counter()

            filtered = hybrid_process(
                noisy,
                reference,
                rnnoise_process
            )

            processing_time = time.perf_counter() - start

            # Ensure comparable lengths
            n = min(
                len(speech),
                len(noisy),
                len(filtered)
            )

            speech = speech[:n]
            noisy = noisy[:n]
            filtered = filtered[:n]

            # Calculate metrics against clean speech reference
            input_snr = snr_db(speech, noisy)
            output_snr = snr_db(speech, filtered)

            improvement = output_snr - input_snr

            # Save enhanced output
            output_path = RESULT_DIR / "filtered_speech.wav"

            sf.write(
                output_path,
                filtered,
                SR
            )

            self.current_audio = {
                "speech": speech,
                "noisy": noisy,
                "filtered": filtered
            }

            self.update_graphs(
                speech,
                noise,
                noisy,
                filtered
            )

            self.input_snr_label.config(
                text=f"Input SNR: {input_snr:.2f} dB"
            )

            self.output_snr_label.config(
                text=f"Output SNR: {output_snr:.2f} dB"
            )

            self.improvement_label.config(
                text=f"Improvement: {improvement:.2f} dB"
            )

            self.time_label.config(
                text=f"Processing Time: {processing_time:.2f} sec"
            )

            self.status_var.set(
                f"Enhancement completed | Saved: {output_path}"
            )

        except Exception as error:

            self.status_var.set("Processing failed")

            messagebox.showerror(
                "TRISHUL VANI Error",
                str(error)
            )

    # ---------------- GRAPH VISUALIZATION ----------------

    def update_graphs(
        self,
        speech,
        noise,
        noisy,
        filtered
    ):

        items = [
            ("Original Speech", speech),
            ("Background Noise", noise),
            ("Noisy Speech", noisy),
            ("TRISHUL VANI - Filtered Speech", filtered)
        ]

        for row, (title, samples) in enumerate(items):

            samples = np.asarray(samples)

            self.axes[row, 0].clear()
            self.axes[row, 1].clear()

            time_axis = np.arange(len(samples)) / SR

            # Waveform
            self.axes[row, 0].plot(
                time_axis,
                samples,
                linewidth=0.5
            )

            self.axes[row, 0].set_title(
                title + " - Waveform"
            )

            self.axes[row, 0].set_xlabel("Time (seconds)")
            self.axes[row, 0].set_ylabel("Amplitude")
            self.axes[row, 0].grid(True, alpha=0.25)

            # Spectrogram
            nfft = min(
                1024,
                max(64, 2 ** int(np.floor(np.log2(len(samples)))))
            )

            self.axes[row, 1].specgram(
                samples,
                NFFT=nfft,
                Fs=SR,
                noverlap=min(
                    int(nfft * 0.75),
                    nfft - 1
                ),
                scale="dB",
                mode="psd"
            )

            self.axes[row, 1].set_title(
                title + " - Spectrogram"
            )

            self.axes[row, 1].set_xlabel("Time (seconds)")
            self.axes[row, 1].set_ylabel("Frequency (Hz)")

        self.fig.suptitle(
            "TRISHUL VANI | Before and After Speech Enhancement",
            fontsize=14,
            fontweight="bold"
        )

        self.canvas.draw()

    # ---------------- PLAYBACK ----------------

    def play_audio(self, kind):

        if kind not in self.current_audio:

            messagebox.showinfo(
                "No Audio",
                "Run the simulation first."
            )
            return

        try:

            import sounddevice as sd

            sd.stop()

            sd.play(
                self.current_audio[kind],
                SR
            )

            self.status_var.set(
                f"Playing {kind} audio..."
            )

        except ImportError:

            messagebox.showerror(
                "Missing Package",
                "Install sounddevice:\n"
                "python -m pip install sounddevice"
            )

        except Exception as error:

            messagebox.showerror(
                "Playback Error",
                str(error)
            )


def main():

    required = [
        SPEECH_DIR,
        NOISE_DIR,
        SRC / "audio_utils.py",
        SRC / "hybrid_controller.py",
        SRC / "rnnoise_adapter.py"
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise SystemExit(
            "Missing required project files:\n" + "\n".join(missing)
        )

    root = tk.Tk()

    TrishulVaniDashboard(root)

    root.mainloop()


if __name__ == "__main__":
    main()