"""
output_formatter.py — Save transcription results as TXT, SRT, or JSON.
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ── Helpers ──────────────────────────────────────────────────────────

def _fmt_timestamp(seconds: float) -> str:
    """Convert seconds → SRT timestamp ``HH:MM:SS,mmm``."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


# ── Public API ───────────────────────────────────────────────────────

def save_txt(result: dict, output_path: Path) -> Path:
    """Save the plain-text transcript."""
    output_path = Path(output_path).with_suffix(".txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result["text"], encoding="utf-8")
    logger.info("Saved TXT: %s", output_path)
    return output_path


def save_srt(result: dict, output_path: Path) -> Path:
    """Save an SRT subtitle file with timestamps."""
    output_path = Path(output_path).with_suffix(".srt")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for idx, seg in enumerate(result["segments"], start=1):
        lines.append(str(idx))
        lines.append(
            f"{_fmt_timestamp(seg['start'])} --> {_fmt_timestamp(seg['end'])}"
        )
        lines.append(seg["text"])
        lines.append("")  # blank separator

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved SRT: %s", output_path)
    return output_path


def save_json(result: dict, output_path: Path) -> Path:
    """Save the full structured result as pretty-printed JSON."""
    output_path = Path(output_path).with_suffix(".json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Saved JSON: %s", output_path)
    return output_path


def save_all(result: dict, output_path: Path) -> list[Path]:
    """Save TXT + SRT + JSON and return the list of created paths."""
    return [
        save_txt(result, output_path),
        save_srt(result, output_path),
        save_json(result, output_path),
    ]


# ── Dispatcher ───────────────────────────────────────────────────────

FORMATTERS = {
    "txt": save_txt,
    "srt": save_srt,
    "json": save_json,
    "all": save_all,
}


def save(result: dict, output_path: Path, fmt: str = "all"):
    """
    Dispatch to the correct formatter.

    Parameters
    ----------
    fmt : str
        One of ``"txt"``, ``"srt"``, ``"json"``, or ``"all"``.
    """
    formatter = FORMATTERS.get(fmt)
    if formatter is None:
        raise ValueError(
            f"Unknown format '{fmt}'. Choose from: {', '.join(FORMATTERS)}"
        )
    return formatter(result, output_path)
