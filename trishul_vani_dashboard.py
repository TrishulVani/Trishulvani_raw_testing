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
        self.configure_styles()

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

    def configure_styles(self):

        self.colors = {
            "background": "#F4F7FB",
            "surface": "#FFFFFF",
            "primary": "#18324B",
            "accent": "#117C83",
            "text": "#26384A",
            "muted": "#66788A",
            "border": "#DCE5EE",
            "status": "#EAF4F4",
            "wave_original": "#3973B9",
            "wave_noise": "#D18A2E",
            "wave_noisy": "#C45B62",
            "wave_filtered": "#168577",
        }

        self.root.configure(bg=self.colors["background"])
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(
            "TFrame",
            background=self.colors["background"]
        )
        style.configure(
            "TLabel",
            background=self.colors["background"],
            foreground=self.colors["text"],
            font=("Segoe UI", 10)
        )
        style.configure(
            "Header.TFrame",
            background=self.colors["primary"]
        )
        style.configure(
            "Header.TLabel",
            background=self.colors["primary"],
            foreground=self.colors["surface"],
            font=("Segoe UI", 23, "bold")
        )
        style.configure(
            "Subtitle.TLabel",
            background=self.colors["primary"],
            foreground="#C9D8E6",
            font=("Segoe UI", 10)
        )
        style.configure(
            "Card.TLabelframe",
            background=self.colors["surface"],
            bordercolor=self.colors["border"],
            relief="solid",
            borderwidth=1
        )
        style.configure(
            "Card.TLabelframe.Label",
            background=self.colors["surface"],
            foreground=self.colors["primary"],
            font=("Segoe UI", 10, "bold")
        )
        style.configure(
            "Field.TFrame",
            background=self.colors["surface"]
        )
        style.configure(
            "FieldLabel.TLabel",
            background=self.colors["surface"],
            foreground=self.colors["muted"],
            font=("Segoe UI", 9, "bold")
        )
        style.configure(
            "MetricCard.TFrame",
            background=self.colors["surface"],
            relief="solid",
            borderwidth=1
        )
        style.configure(
            "MetricCaption.TLabel",
            background=self.colors["surface"],
            foreground=self.colors["muted"],
            font=("Segoe UI", 9)
        )
        style.configure(
            "MetricValue.TLabel",
            background=self.colors["surface"],
            foreground=self.colors["primary"],
            font=("Segoe UI", 11, "bold")
        )
        style.configure(
            "PlotCard.TFrame",
            background=self.colors["surface"],
            bordercolor=self.colors["border"],
            relief="solid",
            borderwidth=1
        )
        style.configure(
            "SectionTitle.TLabel",
            background=self.colors["surface"],
            foreground=self.colors["primary"],
            font=("Segoe UI", 12, "bold")
        )
        style.configure(
            "SectionHint.TLabel",
            background=self.colors["surface"],
            foreground=self.colors["muted"],
            font=("Segoe UI", 9)
        )
        style.configure(
            "Accent.TButton",
            background=self.colors["accent"],
            foreground=self.colors["surface"],
            font=("Segoe UI", 10, "bold"),
            padding=(18, 8)
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#126A78"), ("disabled", "#A9BCC2")],
            foreground=[("disabled", "#F5F7F8")]
        )
        style.configure(
            "TButton",
            font=("Segoe UI", 9),
            padding=(12, 6)
        )
        style.configure(
            "Status.TLabel",
            background=self.colors["status"],
            foreground=self.colors["accent"],
            font=("Segoe UI", 10, "bold"),
            padding=(10, 7)
        )
        style.configure(
            "StatusBar.TFrame",
            background=self.colors["status"]
        )
        style.configure(
            "TCombobox",
            padding=5,
            fieldbackground=self.colors["surface"],
            foreground=self.colors["text"],
            arrowcolor=self.colors["muted"]
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", self.colors["surface"])],
            foreground=[("readonly", self.colors["text"])]
        )

    def build_ui(self):

        header_frame = ttk.Frame(
            self.root,
            style="Header.TFrame",
            padding=(24, 16)
        )
        header_frame.pack(fill="x", padx=18, pady=(16, 10))

        brand = ttk.Frame(
            header_frame,
            style="Header.TFrame"
        )
        brand.pack(anchor="w")

        ttk.Label(
            brand,
            text="TRISHUL VANI",
            style="Header.TLabel"
        ).pack(anchor="w")

        ttk.Label(
            brand,
            text="Adaptive Noise Cancellation and Speech Enhancement",
            style="Subtitle.TLabel"
        ).pack(anchor="w", pady=(2, 0))

        controls = ttk.LabelFrame(
            self.root,
            text="  SIMULATION SETUP  ",
            padding=(14, 12),
            style="Card.TLabelframe"
        )
        controls.pack(fill="x", padx=18, pady=5)

        fields = [
            ("SPEAKER", self.speaker_var, self.speakers, 27),
            ("NOISE CHANNEL", self.channel_var, self.channels, 19),
            ("INPUT SNR", self.snr_var, ["-5", "0", "5", "10"], 9),
        ]
        for column, (caption, variable, values, width) in enumerate(fields):
            field = ttk.Frame(controls, style="Field.TFrame")
            field.grid(row=0, column=column, sticky="ew", padx=(4, 12))
            controls.columnconfigure(column, weight=(3 if column == 0 else 2))
            ttk.Label(
                field,
                text=caption,
                style="FieldLabel.TLabel"
            ).pack(anchor="w", pady=(0, 5))
            ttk.Combobox(
                field,
                textvariable=variable,
                values=values,
                state="readonly",
                width=width
            ).pack(fill="x")

        run_button = ttk.Button(
            controls,
            text="RUN ENHANCEMENT",
            command=self.run_simulation,
            style="Accent.TButton"
        )
        run_button.grid(row=0, column=3, sticky="sew", padx=(8, 4), pady=(18, 0))
        controls.columnconfigure(3, weight=1)

        # Playback buttons
        playback = ttk.LabelFrame(
            self.root,
            text="  LISTEN TO AUDIO  ",
            padding=(12, 10),
            style="Card.TLabelframe"
        )
        playback.pack(fill="x", padx=18, pady=5)

        buttons = [
            ("Original speech", "speech"),
            ("Noisy input", "noisy"),
            ("Enhanced output", "filtered")
        ]

        for column, (label, key) in enumerate(buttons):
            ttk.Button(
                playback,
                text=label,
                command=lambda k=key: self.play_audio(k)
            ).grid(row=0, column=column, sticky="ew", padx=5, pady=2)
            playback.columnconfigure(column, weight=1)

        self.status_var = tk.StringVar(
            value="Ready for simulation"
        )

        status_bar = ttk.Frame(
            self.root,
            style="StatusBar.TFrame",
            padding=(10, 2)
        )
        status_bar.pack(fill="x", padx=18, pady=6)
        ttk.Label(
            status_bar,
            textvariable=self.status_var,
            style="Status.TLabel"
        ).pack(fill="x")

        # Metrics
        metrics = ttk.LabelFrame(
            self.root,
            text="  PERFORMANCE SUMMARY  ",
            padding=(10, 9),
            style="Card.TLabelframe"
        )
        metrics.pack(fill="x", padx=18, pady=5)

        metric_items = [
            ("INPUT SNR", "--", "input_snr_label"),
            ("OUTPUT SNR", "--", "output_snr_label"),
            ("SNR IMPROVEMENT", "--", "improvement_label"),
            ("PROCESSING TIME", "--", "time_label"),
        ]

        for column, (caption, value, attribute) in enumerate(metric_items):
            card = ttk.Frame(
                metrics,
                style="MetricCard.TFrame",
                padding=(12, 9)
            )
            card.grid(
                row=0,
                column=column,
                sticky="ew",
                padx=5,
                pady=3
            )
            metrics.columnconfigure(column, weight=1)
            ttk.Label(
                card,
                text=caption,
                style="MetricCaption.TLabel"
            ).pack(anchor="w")
            value_label = ttk.Label(
                card,
                text=value,
                style="MetricValue.TLabel"
            )
            value_label.pack(anchor="w", pady=(3, 0))
            setattr(self, attribute, value_label)

        # Visualization
        plot_frame = ttk.Frame(
            self.root,
            style="PlotCard.TFrame",
            padding=(12, 9)
        )
        plot_frame.pack(
            fill="both",
            expand=True,
            padx=18,
            pady=(8, 5)
        )

        plot_heading = ttk.Frame(
            plot_frame,
            style="Field.TFrame"
        )
        plot_heading.pack(fill="x", pady=(0, 5))
        ttk.Label(
            plot_heading,
            text="Signal analysis",
            style="SectionTitle.TLabel"
        ).pack(side="left")
        ttk.Label(
            plot_heading,
            text="Waveform and spectrogram comparison",
            style="SectionHint.TLabel"
        ).pack(side="right", pady=(3, 0))

        self.fig, self.axes = plt.subplots(
            4,
            2,
            figsize=(12, 8),
            layout="constrained"
        )
        self.fig.patch.set_facecolor(self.colors["surface"])
        for axis in self.axes.flat:
            axis.set_axis_off()
        self.empty_state = self.fig.text(
            0.5,
            0.5,
            "Choose your audio settings and run an enhancement to see results",
            ha="center",
            va="center",
            fontsize=12,
            color=self.colors["muted"]
        )

        self.canvas = FigureCanvasTkAgg(
            self.fig,
            master=plot_frame
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )
        self.canvas.get_tk_widget().configure(
            background=self.colors["surface"],
            highlightthickness=0
        )

        self.canvas.draw()

        ttk.Label(
            self.root,
            text="TRISHUL VANI  /  HYBRID SPEECH ENHANCEMENT",
            foreground=self.colors["muted"],
            font=("Segoe UI", 8, "bold")
        ).pack(pady=(4, 10))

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
                text=f"{input_snr:.2f} dB"
            )

            self.output_snr_label.config(
                text=f"{output_snr:.2f} dB"
            )

            self.improvement_label.config(
                text=f"{improvement:+.2f} dB"
            )

            self.time_label.config(
                text=f"{processing_time:.2f} sec"
            )

            self.status_var.set(
                "Enhancement complete - output saved to "
                f"results/dashboard/{output_path.name}"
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
            ("Original speech", speech, "wave_original"),
            ("Background noise", noise, "wave_noise"),
            ("Noisy input", noisy, "wave_noisy"),
            ("Enhanced output", filtered, "wave_filtered")
        ]

        if self.empty_state is not None:
            self.empty_state.remove()
            self.empty_state = None

        for row, (title, samples, color_key) in enumerate(items):

            samples = np.asarray(samples)

            self.axes[row, 0].clear()
            self.axes[row, 1].clear()
            self.axes[row, 0].set_axis_on()
            self.axes[row, 1].set_axis_on()
            self.axes[row, 0].set_facecolor("#FAFCFE")
            self.axes[row, 1].set_facecolor("#FAFCFE")

            time_axis = np.arange(len(samples)) / SR

            # Waveform
            self.axes[row, 0].plot(
                time_axis,
                samples,
                linewidth=0.7,
                color=self.colors[color_key]
            )

            self.axes[row, 0].set_title(
                title,
                fontsize=9,
                fontweight="bold",
                color=self.colors["primary"]
            )

            self.axes[row, 0].set_xlabel(
                "Time (seconds)" if row == len(items) - 1 else "",
                fontsize=8
            )
            self.axes[row, 0].set_ylabel("Amplitude", fontsize=8)
            self.axes[row, 0].grid(
                True,
                axis="y",
                alpha=0.22,
                color="#9AABBA"
            )
            self.axes[row, 0].margins(x=0)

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
                mode="psd",
                cmap="magma"
            )

            self.axes[row, 1].set_title(
                f"{title} | spectrogram",
                fontsize=9,
                fontweight="bold",
                color=self.colors["primary"]
            )

            self.axes[row, 1].set_xlabel(
                "Time (seconds)" if row == len(items) - 1 else "",
                fontsize=8
            )
            self.axes[row, 1].set_ylabel("Frequency (Hz)", fontsize=8)

            for axis in (self.axes[row, 0], self.axes[row, 1]):
                axis.tick_params(labelsize=7, colors=self.colors["muted"])
                for spine in axis.spines.values():
                    spine.set_color(self.colors["border"])

        self.fig.suptitle(
            "Audio comparison",
            fontsize=12,
            fontweight="bold",
            color=self.colors["primary"]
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