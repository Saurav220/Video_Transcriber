"""
audio_extractor.py — Extract audio from video files using FFmpeg.
"""

import logging
import subprocess
from pathlib import Path

from .config import AUDIO_SAMPLE_RATE, AUDIO_CHANNELS

logger = logging.getLogger(__name__)


def extract_audio(
    video_path: Path,
    output_dir: Path,
    *,
    output_stem: Path | None = None,
) -> Path:
    """
    Extract the audio track from *video_path* as a 16 kHz mono WAV file
    suitable for Whisper inference.

    Parameters
    ----------
    video_path : Path
        Validated path to the source video.
    output_dir : Path
        Directory where the extracted ``.wav`` will be saved.

    Returns
    -------
    Path
        Absolute path to the extracted WAV file.

    Raises
    ------
    RuntimeError
        If FFmpeg fails or produces a zero-length file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = (
        Path(output_stem)
        if output_stem is not None
        else Path(video_path.stem)
    )
    wav_path = (output_dir / stem).with_suffix(".wav")
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",                      # overwrite without asking
        "-i", str(video_path),
        "-vn",                     # skip video stream
        "-acodec", "pcm_s16le",    # 16-bit PCM
        "-ar", str(AUDIO_SAMPLE_RATE),
        "-ac", str(AUDIO_CHANNELS),
        str(wav_path),
    ]

    logger.info("Extracting audio: %s → %s", video_path.name, wav_path.name)

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed for '{video_path.name}':\n{result.stderr.strip()}"
        )

    # Sanity check — file must be non-trivial (WAV header alone is 44 bytes)
    if wav_path.stat().st_size <= 44:
        wav_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Audio extraction produced an empty file for '{video_path.name}'. "
            "The video may have a silent or unsupported audio track."
        )

    logger.info("Audio extracted: %s (%.1f MB)",
                wav_path.name, wav_path.stat().st_size / (1024 ** 2))
    return wav_path
