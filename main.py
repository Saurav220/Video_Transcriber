#!/usr/bin/env python3
"""
main.py — CLI entry point for Video Transcriber.

Usage examples
--------------
  # Transcribe a single video (auto-detect GPU, default model "base")
  python main.py -i video.mp4

  # Batch-process a folder, use the large model, output all formats
  python main.py -i ./videos -m large -f all

  # Force English, output SRT only
  python main.py -i lecture.mkv -l en -f srt -o ./subtitles
"""

import argparse
import logging
import sys
from pathlib import Path

from video_transcriber.config import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIR,
    WHISPER_MODELS,
    get_device_info,
)
from video_transcriber.file_handler import (
    UnsupportedFormatError,
    discover_files,
)
from video_transcriber.transcriber import TranscriberEngine
from video_transcriber.batch_processor import (
    BatchProcessor,
    print_summary,
    save_summary_csv,
)


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


def _print_banner(device_info: dict) -> None:
    print("\n" + "═" * 60)
    print("  🎬  VIDEO TRANSCRIBER  —  GPU-Accelerated Speech-to-Text")
    print("═" * 60)
    if device_info["device"] == "cuda":
        print(f"  ⚡ Device : {device_info['gpu_name']}")
        print(f"  🧠 VRAM   : {device_info['vram_gb']} GB")
        print(f"  🔧 CUDA   : {device_info['cuda_version']}")
    else:
        print("  💻 Device : CPU  (no CUDA GPU detected)")
    print("═" * 60 + "\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video-transcriber",
        description=(
            "Transcribe video files to text using OpenAI Whisper "
            "(GPU-accelerated).  Accepts a single file or a folder "
            "for batch processing."
        ),
    )
    p.add_argument(
        "-i", "--input", required=True,
        help="Path to a video file OR a folder of videos (batch mode).",
    )
    p.add_argument(
        "-o", "--output", default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: ./{DEFAULT_OUTPUT_DIR}).",
    )
    p.add_argument(
        "-m", "--model", default=DEFAULT_MODEL, choices=WHISPER_MODELS,
        help=f"Whisper model size (default: {DEFAULT_MODEL}).",
    )
    p.add_argument(
        "-f", "--format", default="all",
        choices=["txt", "srt", "json", "all"],
        help="Output format (default: all).",
    )
    p.add_argument(
        "-l", "--language", default=None,
        help="Force language (ISO code, e.g. 'en'). Default: auto-detect.",
    )
    p.add_argument(
        "--no-log", action="store_true",
        help="Skip writing the batch_summary.csv log file.",
    )
    p.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug logging.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)

    logger = logging.getLogger("video_transcriber")

    # ── Device info ──────────────────────────────────────────────
    device_info = get_device_info()
    _print_banner(device_info)

    # ── Discover files ───────────────────────────────────────────
    try:
        files = discover_files(args.input)
    except (FileNotFoundError, UnsupportedFormatError) as exc:
        logger.error(str(exc))
        return 1

    is_batch = len(files) > 1
    mode = "BATCH" if is_batch else "SINGLE"
    print(f"  📂 {mode} MODE — {len(files)} file(s) to transcribe\n")

    # ── Load model ───────────────────────────────────────────────
    engine = TranscriberEngine(
        model_name=args.model,
        device=device_info["device"],
        language=args.language,
    )

    output_dir = Path(args.output)
    input_path = Path(args.input).resolve()
    input_root = input_path if input_path.is_dir() else None

    # ── Run batch processor ──────────────────────────────────────
    processor = BatchProcessor(
        engine=engine,
        output_dir=output_dir,
        output_format=args.format,
        input_root=input_root,
    )

    summary = processor.process(files)

    # ── Print summary ────────────────────────────────────────────
    print_summary(summary)

    # ── Save CSV log ─────────────────────────────────────────────
    if not args.no_log:
        csv_path = save_summary_csv(summary, output_dir)
        print(f"  📋 Summary log: {csv_path}\n")

    # ── Cleanup ──────────────────────────────────────────────────
    engine.release()

    return 1 if summary.failed and not summary.succeeded else 0


if __name__ == "__main__":
    sys.exit(main())
