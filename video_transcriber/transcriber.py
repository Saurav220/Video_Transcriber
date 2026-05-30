"""
transcriber.py — GPU-accelerated speech-to-text using OpenAI Whisper.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import torch
import whisper

from .config import DEFAULT_MODEL, detect_device

logger = logging.getLogger(__name__)


class TranscriberEngine:
    """
    Loads an OpenAI Whisper model and transcribes audio files.

    Parameters
    ----------
    model_name : str
        Whisper model size (``tiny``, ``base``, ``small``, ``medium``, ``large``).
    device : str or None
        ``"cuda"`` or ``"cpu"``. Auto-detected if *None*.
    language : str or None
        ISO-639 language code to force (e.g. ``"en"``).
        *None* lets Whisper auto-detect the language.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        language: Optional[str] = None,
    ):
        self.device = device or detect_device()
        self.language = language
        self.model_name = model_name

        # FP16 is only reliable on GPUs with compute capability >= 7.0
        # (Turing and later).  Older GPUs like GTX 1650 Ti (CC 7.5 is fine,
        # but some 16-series mobile chips report 7.5 yet still produce NaN
        # with Whisper fp16).  We therefore check CC and also add a runtime
        # NaN fallback.
        self._use_fp16 = False
        if self.device == "cuda":
            cc = torch.cuda.get_device_capability(0)
            self._use_fp16 = cc >= (7, 0)
            logger.info("CUDA compute capability: %d.%d  →  fp16=%s",
                        cc[0], cc[1], self._use_fp16)

        logger.info(
            "Loading Whisper '%s' model on %s …", model_name, self.device
        )
        t0 = time.time()

        try:
            self.model = whisper.load_model(model_name, device=self.device)
        except torch.cuda.OutOfMemoryError:
            logger.warning(
                "CUDA out of memory loading '%s' — falling back to CPU",
                model_name,
            )
            self.device = "cpu"
            self._use_fp16 = False
            self.model = whisper.load_model(model_name, device="cpu")

        logger.info("Model loaded in %.1f s", time.time() - t0)

    # ── public API ───────────────────────────────────────────────────

    def transcribe(self, audio_path: Path) -> dict:
        """
        Transcribe *audio_path* and return a result dict.

        Returns
        -------
        dict
            ``{"text": str, "segments": [{"start": float, "end": float, "text": str}, ...],
               "language": str, "duration": float, "elapsed": float, "device": str}``
        """
        audio_path = Path(audio_path)
        logger.info("Transcribing: %s", audio_path.name)

        options: dict = {"fp16": self._use_fp16}
        if self.language:
            options["language"] = self.language

        t0 = time.time()

        try:
            result = self.model.transcribe(str(audio_path), **options)
        except torch.cuda.OutOfMemoryError:
            logger.warning(
                "CUDA OOM during transcription — retrying on CPU"
            )
            self.model = self.model.cpu()
            self.device = "cpu"
            options["fp16"] = False
            result = self.model.transcribe(str(audio_path), **options)
        except (ValueError, RuntimeError) as exc:
            # Catch NaN-related errors (fp16 producing invalid logits)
            if self._use_fp16:
                logger.warning(
                    "fp16 inference failed (%s) — retrying with fp32", exc
                )
                self._use_fp16 = False
                options["fp16"] = False
                result = self.model.transcribe(str(audio_path), **options)
            else:
                raise

        elapsed = time.time() - t0

        segments = [
            {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
            }
            for seg in result.get("segments", [])
        ]

        duration = segments[-1]["end"] if segments else 0.0

        output = {
            "text": result["text"].strip(),
            "segments": segments,
            "language": result.get("language", "unknown"),
            "duration": round(duration, 2),
            "elapsed": round(elapsed, 2),
            "device": self.device,
        }

        speed = duration / elapsed if elapsed > 0 else 0
        logger.info(
            "Done in %.1f s  |  audio %.1f s  |  %.1fx realtime  |  lang=%s",
            elapsed, duration, speed, output["language"],
        )

        return output

    def release(self) -> None:
        """Free GPU memory."""
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Model released, GPU cache cleared")
