"""
batch_processor.py — Fault-tolerant batch processing controller with
per-file timing, summary log, and CSV report generation.
"""

import csv
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .audio_extractor import extract_audio
from .config import DEFAULT_OUTPUT_DIR
from .file_handler import (
    CorruptedFileError,
    NoAudioStreamError,
    UnsupportedFormatError,
    build_output_stems,
)
from .output_formatter import save
from .transcriber import TranscriberEngine

logger = logging.getLogger(__name__)


# ── Result dataclass ─────────────────────────────────────────────────

@dataclass
class FileResult:
    """Outcome of processing a single video file."""
    filename: str
    status: str = "pending"      # "pending" → "success" | "failed" | "skipped"
    error: Optional[str] = None
    language: Optional[str] = None
    audio_duration: float = 0.0
    transcribe_time: float = 0.0
    speed_factor: float = 0.0
    output_files: List[str] = field(default_factory=list)


@dataclass
class BatchSummary:
    """Aggregate summary for a batch run."""
    total_files: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    total_audio_duration: float = 0.0
    total_elapsed: float = 0.0
    results: List[FileResult] = field(default_factory=list)
    device: str = ""
    model: str = ""
    started_at: str = ""


# ── Batch Processor ─────────────────────────────────────────────────

class BatchProcessor:
    """
    Processes a list of video files sequentially with fault tolerance.

    - Each file is extracted → transcribed → formatted independently.
    - If one file fails, processing continues with the next.
    - A per-file summary is collected and can be exported as CSV.

    Parameters
    ----------
    engine : TranscriberEngine
        A pre-loaded Whisper engine.
    output_dir : Path
        Root directory for all outputs.
    output_format : str
        One of ``"txt"``, ``"srt"``, ``"json"``, ``"all"``.
    """

    def __init__(
        self,
        engine: TranscriberEngine,
        output_dir: Path = Path(DEFAULT_OUTPUT_DIR),
        output_format: str = "all",
        input_root: Path | None = None,
    ):
        self.engine = engine
        self.output_dir = Path(output_dir)
        self.output_format = output_format
        self.input_root = Path(input_root).resolve() if input_root else None

    def process(self, files: List[Path]) -> BatchSummary:
        """
        Process all *files* and return a :class:`BatchSummary`.

        Files that fail are logged and skipped — processing never
        stops on a single failure.
        """
        summary = BatchSummary(
            total_files=len(files),
            device=self.engine.device,
            model=self.engine.model_name,
            started_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

        batch_t0 = time.time()
        stem_map = build_output_stems(files, self.input_root)

        for idx, video_path in enumerate(files, 1):
            header = f"[{idx}/{len(files)}]  {video_path.name}"
            print(f"\n  ▶  {header}")
            print(f"     {'─' * len(header)}")

            result = self._process_single(
                video_path, stem_map[video_path.resolve()]
            )
            summary.results.append(result)

            if result.status == "success":
                summary.succeeded += 1
                summary.total_audio_duration += result.audio_duration
                speed = (f"{result.speed_factor:.1f}x realtime"
                         if result.speed_factor else "N/A")
                print(f"     ✅ Done in {result.transcribe_time:.1f}s "
                      f"({speed})  lang={result.language}")
                for p in result.output_files:
                    print(f"        📄 {p}")
            elif result.status == "failed":
                summary.failed += 1
                print(f"     ❌ Failed: {result.error}")
            else:
                summary.skipped += 1
                print(f"     ⏭  Skipped: {result.error}")

        summary.total_elapsed = time.time() - batch_t0
        return summary

    def _process_single(self, video_path: Path, output_stem: Path) -> FileResult:
        """Process one file, catching all expected errors."""
        fr = FileResult(filename=video_path.name)

        try:
            # 1. Extract audio
            wav_path = extract_audio(
                video_path,
                self.output_dir / "_audio",
                output_stem=output_stem,
            )

            # 2. Transcribe
            result = self.engine.transcribe(wav_path)

            # 3. Save outputs
            out_stem = self.output_dir / output_stem
            saved = save(result, out_stem, fmt=self.output_format)

            # 4. Record result
            fr.status = "success"
            fr.language = result.get("language", "?")
            fr.audio_duration = result.get("duration", 0.0)
            fr.transcribe_time = result.get("elapsed", 0.0)
            fr.speed_factor = (
                fr.audio_duration / fr.transcribe_time
                if fr.transcribe_time > 0 else 0.0
            )
            if isinstance(saved, list):
                fr.output_files = [str(p) for p in saved]
            else:
                fr.output_files = [str(saved)]

        except (UnsupportedFormatError, NoAudioStreamError) as exc:
            fr.status = "skipped"
            fr.error = str(exc)
            logger.warning("Skipped %s: %s", video_path.name, exc)

        except (CorruptedFileError, RuntimeError, Exception) as exc:
            fr.status = "failed"
            fr.error = str(exc)
            logger.error("Failed %s: %s", video_path.name, exc)

        return fr


# ── Summary output helpers ───────────────────────────────────────────

def print_summary(summary: BatchSummary) -> None:
    """Print a human-readable batch summary to stdout."""
    print("\n" + "═" * 64)
    print("  📊  BATCH PROCESSING SUMMARY")
    print("═" * 64)
    print(f"  Started  : {summary.started_at}")
    print(f"  Model    : {summary.model}")
    print(f"  Device   : {summary.device}")
    print(f"  Total    : {summary.total_files} file(s)")
    print(f"  ✅ OK    : {summary.succeeded}")
    print(f"  ❌ Failed : {summary.failed}")
    print(f"  ⏭  Skip  : {summary.skipped}")
    total_audio = summary.total_audio_duration
    print(f"  🎵 Audio : {total_audio:.1f}s "
          f"({total_audio / 60:.1f} min)")
    print(f"  ⏱  Time  : {summary.total_elapsed:.1f}s "
          f"({summary.total_elapsed / 60:.1f} min)")
    if summary.total_elapsed > 0 and total_audio > 0:
        overall_speed = total_audio / summary.total_elapsed
        print(f"  🚀 Speed : {overall_speed:.1f}x realtime")
    print("═" * 64)

    # Per-file detail table
    if summary.results:
        print("\n  ┌─────────────────────────────────────────"
              "───────────────────┐")
        print(f"  │ {'File':<30} {'Status':<9} {'Time':>7} "
              f"{'Audio':>7} {'Speed':>7} │")
        print("  ├─────────────────────────────────────────"
              "───────────────────┤")
        for r in summary.results:
            name = r.filename[:28] + ".." if len(r.filename) > 30 else r.filename
            t = f"{r.transcribe_time:.1f}s" if r.transcribe_time else "—"
            a = f"{r.audio_duration:.1f}s" if r.audio_duration else "—"
            s = f"{r.speed_factor:.1f}x" if r.speed_factor else "—"
            print(f"  │ {name:<30} {r.status:<9} {t:>7} {a:>7} {s:>7} │")
        print("  └─────────────────────────────────────────"
              "───────────────────┘")
    print()


def save_summary_csv(summary: BatchSummary, output_dir: Path) -> Path:
    """Write a CSV summary log to *output_dir/batch_summary.csv*."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "batch_summary.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "File", "Status", "Error", "Language",
            "Audio Duration (s)", "Transcribe Time (s)",
            "Speed Factor", "Output Files",
        ])
        for r in summary.results:
            writer.writerow([
                r.filename,
                r.status,
                r.error or "",
                r.language or "",
                round(r.audio_duration, 2),
                round(r.transcribe_time, 2),
                round(r.speed_factor, 2),
                "; ".join(r.output_files),
            ])

    # Append aggregate row
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([])
        writer.writerow(["TOTAL", f"{summary.succeeded} OK / "
                         f"{summary.failed} failed / "
                         f"{summary.skipped} skipped",
                         "", "", round(summary.total_audio_duration, 2),
                         round(summary.total_elapsed, 2),
                         "", ""])

    logger.info("Summary CSV saved: %s", csv_path)
    return csv_path
