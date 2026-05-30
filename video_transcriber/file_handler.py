"""
file_handler.py — Input validation and batch file discovery.
"""

import logging
import subprocess
from pathlib import Path
from typing import List

from .config import SUPPORTED_VIDEO_EXTENSIONS

logger = logging.getLogger(__name__)


# ── Custom exceptions ────────────────────────────────────────────────

class UnsupportedFormatError(Exception):
    """Raised when a file has an unsupported extension."""


class CorruptedFileError(Exception):
    """Raised when FFprobe cannot read the file."""


class NoAudioStreamError(Exception):
    """Raised when the video file contains no audio stream."""


# ── Validation helpers ───────────────────────────────────────────────

def _check_ffmpeg_installed() -> None:
    """Raise RuntimeError if ffmpeg / ffprobe are not on PATH."""
    for tool in ("ffmpeg", "ffprobe"):
        try:
            subprocess.run(
                [tool, "-version"],
                capture_output=True,
                check=True,
            )
        except FileNotFoundError:
            raise RuntimeError(
                f"'{tool}' is not installed or not on PATH. "
                "Install FFmpeg: https://ffmpeg.org/download.html"
            )


def validate_file(path: Path) -> Path:
    """
    Validate that *path* is an existing video file with a supported
    extension and can be probed by FFprobe.

    Returns the resolved ``Path`` on success.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    UnsupportedFormatError
        If the extension is not in ``SUPPORTED_VIDEO_EXTENSIONS``.
    CorruptedFileError
        If FFprobe cannot read the file container.
    NoAudioStreamError
        If the file has no audio stream.
    """
    path = Path(path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported format '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}"
        )

    _check_ffmpeg_installed()

    # Quick FFprobe container check
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise CorruptedFileError(
            f"FFprobe could not read '{path.name}': {result.stderr.strip()}"
        )

    # Check for audio stream
    audio_check = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if not audio_check.stdout.strip():
        raise NoAudioStreamError(
            f"No audio stream found in '{path.name}'. Cannot transcribe."
        )

    logger.info("Validated: %s", path.name)
    return path


def discover_files(path: str | Path) -> List[Path]:
    """
    If *path* is a single file, validate and return it in a list.
    If *path* is a directory, recursively collect all supported video
    files, validate each, and return the list sorted by name.
    """
    path = Path(path).resolve()

    if path.is_file():
        return [validate_file(path)]

    if path.is_dir():
        files = sorted(
            f for f in path.rglob("*")
            if f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        )
        if not files:
            raise FileNotFoundError(
                f"No supported video files found in '{path}'"
            )
        validated = []
        for f in files:
            try:
                validated.append(validate_file(f))
            except (CorruptedFileError, NoAudioStreamError) as exc:
                logger.warning("Skipping %s: %s", f.name, exc)
        if not validated:
            raise FileNotFoundError(
                "All discovered files were corrupted or had no audio."
            )
        return validated

    raise FileNotFoundError(f"Path does not exist: {path}")


def resolve_output_stem(video_path: Path, input_root: Path | None = None) -> Path:
    """
    Return an output path stem (no extension) for a video file.

    When *input_root* is a directory, mirror sub-folder layout so
    ``batch/ep1/clip.mp4`` maps to ``ep1/clip`` instead of only ``clip``.
    """
    video_path = Path(video_path).resolve()
    if input_root is not None:
        root = Path(input_root).resolve()
        if root.is_dir():
            try:
                return video_path.relative_to(root).with_suffix("")
            except ValueError:
                pass
    return Path(video_path.stem)


def build_output_stems(
    files: List[Path],
    input_root: Path | None = None,
) -> dict[Path, Path]:
    """
    Map each video to a unique output stem within a batch.

    Handles duplicate basenames in different subfolders and same-stem
    files with different extensions (e.g. ``clip.mp4`` and ``clip.mkv``).
    """
    stems: dict[Path, Path] = {}
    seen: dict[str, int] = {}

    for video_path in files:
        resolved = Path(video_path).resolve()
        stem = resolve_output_stem(resolved, input_root)
        key = str(stem).replace("\\", "/").lower()
        count = seen.get(key, 0) + 1
        seen[key] = count
        if count > 1:
            stem = stem.parent / f"{stem.name}_{count}"
        stems[resolved] = stem

    return stems
