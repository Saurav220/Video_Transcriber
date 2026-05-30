"""
config.py — Application settings, constants, and GPU detection.
"""

import logging
import torch

logger = logging.getLogger(__name__)

# ── Supported input formats ──────────────────────────────────────────
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v"}

# ── Whisper model sizes (ascending quality / descending speed) ───────
WHISPER_MODELS = ("tiny", "base", "small", "medium", "large")
DEFAULT_MODEL = "base"

# ── Audio extraction defaults ────────────────────────────────────────
AUDIO_SAMPLE_RATE = 16_000      # Whisper expects 16 kHz
AUDIO_CHANNELS = 1              # mono

# ── Output defaults ─────────────────────────────────────────────────
DEFAULT_OUTPUT_DIR = "output"
OUTPUT_FORMATS = ("txt", "srt", "json")

# ── Whisper language codes (subset — "" means auto-detect) ───────────
LANGUAGES = {
    "Auto-detect": None,
    "English": "en",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Japanese": "ja",
    "Chinese": "zh",
    "Portuguese": "pt",
    "Russian": "ru",
    "Korean": "ko",
    "Arabic": "ar",
    "Italian": "it",
}


def detect_device() -> str:
    """
    Return the best available compute device.

    Returns
    -------
    str
        ``"cuda"`` if an NVIDIA GPU with CUDA is available, else ``"cpu"``.
    """
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logger.info("GPU detected: %s (%.1f GB VRAM)", gpu_name, vram)
        return "cuda"

    logger.info("No CUDA GPU found — falling back to CPU")
    return "cpu"


def get_device_info() -> dict:
    """
    Return a dict with device details for display purposes.
    """
    device = detect_device()
    info = {"device": device}
    if device == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["vram_gb"] = round(props.total_memory / (1024 ** 3), 1)
        info["cuda_version"] = torch.version.cuda or "N/A"
    return info
