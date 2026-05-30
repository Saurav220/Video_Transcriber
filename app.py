#!/usr/bin/env python3
"""
app.py — CustomTkinter desktop GUI for Video Transcriber.

Launch with:
    python app.py
"""

import tempfile
import logging
import threading
from pathlib import Path

import customtkinter as ctk

from video_transcriber.config import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIR,
    LANGUAGES,
    SUPPORTED_VIDEO_EXTENSIONS,
    WHISPER_MODELS,
    get_device_info,
)
from video_transcriber.audio_extractor import extract_audio
from video_transcriber.transcriber import TranscriberEngine
from video_transcriber.output_formatter import save_txt
from video_transcriber.file_handler import build_output_stems, discover_files
from video_transcriber.batch_processor import BatchProcessor, save_summary_csv

logging.basicConfig(
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger("video_transcriber.ui")

# ── Appearance ──────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ── Color palette ───────────────────────────────────────────────────
BG_DARK = "#0f0f14"
CARD_BG = "#1a1a24"
ACCENT = "#6366f1"          # indigo-500
ACCENT_HOVER = "#818cf8"    # indigo-400
TEXT_PRIMARY = "#e2e8f0"
TEXT_SECONDARY = "#94a3b8"
SUCCESS_GREEN = "#22c55e"
BORDER_COLOR = "#2d2d3d"


class VideoTranscriberApp(ctk.CTk):
    """Main application window."""

    def __init__(self):
        super().__init__()

        # ── Window setup ────────────────────────────────────────────
        self.title("🎬 Video Transcriber")
        self.geometry("900x720")
        self.minsize(780, 620)
        self.configure(fg_color=BG_DARK)

        self._engine: TranscriberEngine | None = None
        self._engine_model: str | None = None
        self._video_path: Path | None = None
        self._folder_path: Path | None = None
        self._input_mode: str = "file"   # "file" or "folder"
        self._output_dir: Path = Path(DEFAULT_OUTPUT_DIR)

        self._build_ui()
        self._show_device_info()

    # ── UI construction ─────────────────────────────────────────────

    def _build_ui(self):
        # Make root grid responsive
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)  # transcript area expands

        # ── Header ──────────────────────────────────────────────────
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=24, pady=(20, 4), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header,
            text="🎬  Video Transcriber",
            font=ctk.CTkFont(size=26, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).grid(row=0, column=0, sticky="w")

        self._device_label = ctk.CTkLabel(
            header,
            text="",
            font=ctk.CTkFont(size=13),
            text_color=TEXT_SECONDARY,
            anchor="e",
        )
        self._device_label.grid(row=0, column=1, sticky="e")

        # ── Controls card ───────────────────────────────────────────
        card = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=BORDER_COLOR)
        card.grid(row=1, column=0, padx=24, pady=10, sticky="ew")
        card.grid_columnconfigure(1, weight=1)

        # Row 0 — Video input (file or folder)
        ctk.CTkLabel(card, text="Input", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_SECONDARY).grid(
            row=0, column=0, padx=(16, 8), pady=(16, 6), sticky="w"
        )
        self._file_entry = ctk.CTkEntry(
            card, placeholder_text="Select a video file or folder…", state="disabled",
            fg_color="#12121c", border_color=BORDER_COLOR, text_color=TEXT_PRIMARY,
        )
        self._file_entry.grid(row=0, column=1, padx=4, pady=(16, 6), sticky="ew")

        browse_frame = ctk.CTkFrame(card, fg_color="transparent")
        browse_frame.grid(row=0, column=2, padx=(4, 16), pady=(16, 6))
        ctk.CTkButton(
            browse_frame, text="📄 File", width=70, fg_color=ACCENT, hover_color=ACCENT_HOVER,
            command=self._browse_video,
        ).pack(side="left", padx=(0, 4))
        ctk.CTkButton(
            browse_frame, text="📁 Folder", width=80, fg_color="#4f46e5", hover_color=ACCENT_HOVER,
            command=self._browse_folder,
        ).pack(side="left")

        # Row 1 — Output folder
        ctk.CTkLabel(card, text="Output Folder", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_SECONDARY).grid(
            row=1, column=0, padx=(16, 8), pady=6, sticky="w"
        )
        self._out_entry = ctk.CTkEntry(
            card, placeholder_text=str(self._output_dir), state="disabled",
            fg_color="#12121c", border_color=BORDER_COLOR, text_color=TEXT_PRIMARY,
        )
        self._out_entry.grid(row=1, column=1, padx=4, pady=6, sticky="ew")
        ctk.CTkButton(
            card, text="Browse", width=90, fg_color=ACCENT, hover_color=ACCENT_HOVER,
            command=self._browse_output,
        ).grid(row=1, column=2, padx=(4, 16), pady=6)

        # Row 2 — Model + Language + Transcribe button
        opts = ctk.CTkFrame(card, fg_color="transparent")
        opts.grid(row=2, column=0, columnspan=3, padx=16, pady=(6, 16), sticky="ew")
        opts.grid_columnconfigure(3, weight=1)

        ctk.CTkLabel(opts, text="Model", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_SECONDARY).grid(
            row=0, column=0, padx=(0, 6), sticky="w"
        )
        self._model_var = ctk.StringVar(value=DEFAULT_MODEL)
        ctk.CTkOptionMenu(
            opts, variable=self._model_var, values=list(WHISPER_MODELS),
            width=120, fg_color="#12121c", button_color=ACCENT, button_hover_color=ACCENT_HOVER,
            dropdown_fg_color=CARD_BG, dropdown_hover_color=ACCENT,
        ).grid(row=0, column=1, padx=(0, 20))

        ctk.CTkLabel(opts, text="Language", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_SECONDARY).grid(
            row=0, column=2, padx=(0, 6), sticky="w"
        )
        self._lang_var = ctk.StringVar(value="Auto-detect")
        ctk.CTkOptionMenu(
            opts, variable=self._lang_var, values=list(LANGUAGES.keys()),
            width=150, fg_color="#12121c", button_color=ACCENT, button_hover_color=ACCENT_HOVER,
            dropdown_fg_color=CARD_BG, dropdown_hover_color=ACCENT,
        ).grid(row=0, column=3, padx=(0, 20), sticky="w")

        self._transcribe_btn = ctk.CTkButton(
            opts, text="🚀  Transcribe", width=160, height=38,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            command=self._on_transcribe,
        )
        self._transcribe_btn.grid(row=0, column=4, sticky="e")

        # ── Status bar ──────────────────────────────────────────────
        self._status_label = ctk.CTkLabel(
            self, text="Ready", font=ctk.CTkFont(size=13),
            text_color=TEXT_SECONDARY, anchor="w",
        )
        self._status_label.grid(row=2, column=0, padx=28, pady=(0, 2), sticky="ew")

        # ── Progress bar ────────────────────────────────────────────
        self._progress = ctk.CTkProgressBar(
            self, progress_color=ACCENT, fg_color="#12121c", height=6, corner_radius=3,
        )
        self._progress.grid(row=2, column=0, padx=28, pady=(24, 0), sticky="ew")
        self._progress.set(0)

        # ── Transcript area ─────────────────────────────────────────
        transcript_frame = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=BORDER_COLOR)
        transcript_frame.grid(row=3, column=0, padx=24, pady=(10, 6), sticky="nsew")
        transcript_frame.grid_rowconfigure(1, weight=1)
        transcript_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            transcript_frame, text="📝  Transcript",
            font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_PRIMARY, anchor="w",
        ).grid(row=0, column=0, padx=16, pady=(12, 4), sticky="w")

        self._transcript_box = ctk.CTkTextbox(
            transcript_frame, wrap="word", state="disabled",
            font=ctk.CTkFont(family="Consolas", size=13),
            fg_color="#12121c", text_color=TEXT_PRIMARY,
            border_width=0, corner_radius=8,
        )
        self._transcript_box.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="nsew")

        # ── Stats bar at bottom ─────────────────────────────────────
        self._stats_label = ctk.CTkLabel(
            self, text="", font=ctk.CTkFont(size=12),
            text_color=TEXT_SECONDARY, anchor="w",
        )
        self._stats_label.grid(row=4, column=0, padx=28, pady=(2, 14), sticky="ew")

    # ── Helpers ─────────────────────────────────────────────────────

    def _show_device_info(self):
        info = get_device_info()
        if info["device"] == "cuda":
            label = f"⚡ GPU: {info['gpu_name']}  •  {info['vram_gb']} GB VRAM  •  CUDA {info['cuda_version']}"
        else:
            label = "💻 CPU mode (no CUDA GPU detected)"
        self._device_label.configure(text=label)

    def _browse_video(self):
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_VIDEO_EXTENSIONS))
        path = ctk.filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video files", exts), ("All files", "*.*")],
        )
        if path:
            self._video_path = Path(path)
            self._folder_path = None
            self._input_mode = "file"
            self._file_entry.configure(state="normal")
            self._file_entry.delete(0, "end")
            self._file_entry.insert(0, f"📄 {self._video_path}")
            self._file_entry.configure(state="disabled")

    def _browse_folder(self):
        path = ctk.filedialog.askdirectory(title="Select Folder with Videos")
        if path:
            self._folder_path = Path(path)
            self._video_path = None
            self._input_mode = "folder"
            self._file_entry.configure(state="normal")
            self._file_entry.delete(0, "end")
            self._file_entry.insert(0, f"📁 {self._folder_path}")
            self._file_entry.configure(state="disabled")

    def _browse_output(self):
        path = ctk.filedialog.askdirectory(title="Select Output Folder")
        if path:
            self._output_dir = Path(path)
            self._out_entry.configure(state="normal")
            self._out_entry.delete(0, "end")
            self._out_entry.insert(0, str(self._output_dir))
            self._out_entry.configure(state="disabled")

    def _set_status(self, text: str):
        self._status_label.configure(text=text)

    def _set_progress(self, value: float):
        self._progress.set(value)

    def _set_transcript(self, text: str):
        self._transcript_box.configure(state="normal")
        self._transcript_box.delete("1.0", "end")
        self._transcript_box.insert("1.0", text)
        self._transcript_box.configure(state="disabled")

    def _set_stats(self, text: str):
        self._stats_label.configure(text=text)

    def _set_transcribe_idle(self):
        """Re-enable the Transcribe button (must run on the main/UI thread)."""
        self._transcribe_btn.configure(state="normal", text="🚀  Transcribe")

    def _set_transcribe_busy(self):
        self._transcribe_btn.configure(state="disabled", text="⏳  Processing…")

    # ── Transcription ───────────────────────────────────────────────

    def _get_engine(self, model_name: str) -> TranscriberEngine:
        """Return a cached engine, reloading only if the model changed."""
        if self._engine is None or self._engine_model != model_name:
            if self._engine is not None:
                self._engine.release()
            device_info = get_device_info()
            self._engine = TranscriberEngine(
                model_name=model_name,
                device=device_info["device"],
            )
            self._engine_model = model_name
        return self._engine

    def _on_transcribe(self):
        if self._input_mode == "file" and self._video_path is None:
            self._set_status("⚠️  Please select a video file first.")
            return
        if self._input_mode == "folder" and self._folder_path is None:
            self._set_status("⚠️  Please select a folder first.")
            return

        self._set_transcribe_busy()
        self._set_transcript("")
        self._set_stats("")
        self._set_progress(0)

        if self._input_mode == "folder":
            thread = threading.Thread(target=self._run_batch_pipeline, daemon=True)
        else:
            thread = threading.Thread(target=self._run_pipeline, daemon=True)
        thread.start()

    def _run_pipeline(self):
        """Run the full extract → transcribe → save pipeline off the UI thread."""
        try:
            video_path = self._video_path
            model_name = self._model_var.get()
            lang_name = self._lang_var.get()
            language = LANGUAGES.get(lang_name)

            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir = Path(tmpdir)

                # 1. Extract audio
                self.after(0, self._set_status, "🔊  Extracting audio…")
                self.after(0, self._set_progress, 0.1)
                wav_path = extract_audio(video_path, tmpdir)

                # 2. Load / cache model
                self.after(0, self._set_status, f"🧠  Loading '{model_name}' model…")
                self.after(0, self._set_progress, 0.25)
                engine = self._get_engine(model_name)
                if language:
                    engine.language = language
                else:
                    engine.language = None

                # 3. Transcribe
                self.after(0, self._set_status, f"🎤  Transcribing with '{model_name}'…")
                self.after(0, self._set_progress, 0.4)
                result = engine.transcribe(wav_path)

                # 4. Save TXT only
                self.after(0, self._set_status, "💾  Saving .txt file…")
                self.after(0, self._set_progress, 0.9)
                self._output_dir.mkdir(parents=True, exist_ok=True)
                out_base = self._output_dir / video_path.stem
                txt_path = save_txt(result, out_base)

            # 5. Show results
            speed = result["duration"] / result["elapsed"] if result["elapsed"] else 0
            stats = (
                f"Language: {result['language']}  •  "
                f"Duration: {result['duration']:.1f}s  •  "
                f"Transcribed in: {result['elapsed']:.1f}s  •  "
                f"Speed: {speed:.1f}× realtime  •  "
                f"Device: {result['device']}  •  "
                f"Saved: {txt_path.name}"
            )

            self.after(0, self._set_transcript, result["text"])
            self.after(0, self._set_stats, stats)
            self.after(0, self._set_status, f"✅  Done — saved to {txt_path}")
            self.after(0, self._set_progress, 1.0)

        except Exception as exc:
            logger.exception("Transcription failed")
            self.after(0, self._set_status, f"❌  Error: {exc}")
            self.after(0, self._set_progress, 0)

        finally:
            self.after(0, self._set_transcribe_idle)

    def _run_batch_pipeline(self):
        """Run batch processing for all videos in a folder."""
        try:
            folder_path = self._folder_path
            model_name = self._model_var.get()
            lang_name = self._lang_var.get()
            language = LANGUAGES.get(lang_name)

            # 1. Discover files
            self.after(0, self._set_status, "🔍  Scanning folder for video files…")
            self.after(0, self._set_progress, 0.02)
            files = discover_files(folder_path)
            stem_map = build_output_stems(files, folder_path)
            total = len(files)
            self.after(0, self._set_status, f"📂  Found {total} video(s). Loading model…")

            # 2. Load / cache model
            self.after(0, self._set_progress, 0.05)
            engine = self._get_engine(model_name)
            engine.language = language if language else None

            # 3. Process each file
            self._output_dir.mkdir(parents=True, exist_ok=True)
            succeeded = 0
            failed = 0
            results_log = []  # For the transcript summary

            for idx, video_path in enumerate(files, 1):
                file_label = f"[{idx}/{total}]  {video_path.name}"
                progress_base = 0.05 + (0.90 * (idx - 1) / total)

                try:
                    # Extract audio
                    self.after(0, self._set_status, f"🔊  {file_label} — extracting audio…")
                    self.after(0, self._set_progress, progress_base)

                    output_stem = stem_map[video_path.resolve()]

                    with tempfile.TemporaryDirectory() as tmpdir:
                        wav_path = extract_audio(
                            video_path, Path(tmpdir), output_stem=output_stem
                        )

                        # Transcribe
                        self.after(0, self._set_status, f"🎤  {file_label} — transcribing…")
                        self.after(0, self._set_progress, progress_base + 0.45 * (0.90 / total))
                        result = engine.transcribe(wav_path)

                        # Save TXT
                        out_base = self._output_dir / output_stem
                        txt_path = save_txt(result, out_base)

                    speed = result["duration"] / result["elapsed"] if result["elapsed"] else 0
                    results_log.append(
                        f"✅  {video_path.name}\n"
                        f"    Duration: {result['duration']:.1f}s  •  "
                        f"Time: {result['elapsed']:.1f}s  •  "
                        f"Speed: {speed:.1f}×  •  "
                        f"Saved: {txt_path.name}"
                    )
                    succeeded += 1

                except Exception as exc:
                    logger.warning("Batch item failed: %s — %s", video_path.name, exc)
                    results_log.append(f"❌  {video_path.name}\n    Error: {exc}")
                    failed += 1

            # 4. Show batch summary
            summary_text = (
                f"{'═' * 50}\n"
                f"  BATCH SUMMARY\n"
                f"{'═' * 50}\n"
                f"  Total: {total}  •  ✅ OK: {succeeded}  •  ❌ Failed: {failed}\n"
                f"{'═' * 50}\n\n"
                + "\n\n".join(results_log)
            )

            stats = f"Batch: {succeeded}/{total} succeeded  •  Output: {self._output_dir}"

            self.after(0, self._set_transcript, summary_text)
            self.after(0, self._set_stats, stats)
            self.after(0, self._set_status, f"✅  Batch done — {succeeded}/{total} files transcribed")
            self.after(0, self._set_progress, 1.0)

        except Exception as exc:
            logger.exception("Batch transcription failed")
            self.after(0, self._set_status, f"❌  Error: {exc}")
            self.after(0, self._set_progress, 0)

        finally:
            self.after(0, self._set_transcribe_idle)


if __name__ == "__main__":
    app = VideoTranscriberApp()
    app.mainloop()
