"""Kokoro-82M model wrapper.

The model is loaded exactly once per process and kept in memory; every chunk
request reuses the same ``KModel`` and ``KPipeline`` instances. Generation is
threaded because torch inference blocks the calling thread.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

from tts.alignment import SpokenToken
from tts.audio import float32_to_wav
from utils.config import Settings


@dataclass
class SynthResult:
    """Audio plus spoken-word timestamps for one generated chunk."""

    wav_bytes: bytes
    tokens: list[SpokenToken]
    duration_seconds: float
    sample_rate: int


class KokoroEngine:
    """Singleton-friendly wrapper around hexgrad's ``kokoro`` library."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._model = None
        self._pipeline = None
        self._lock = threading.Lock()

    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model once (idempotent, thread-safe)."""
        with self._lock:
            if self._model is not None:
                return
            import torch
            from kokoro import KModel, KPipeline

            device = self._settings.kokoro_device
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"

            model = KModel(repo_id=self._settings.kokoro_repo_id)
            model.to(device).eval()
            pipeline = KPipeline(
                lang_code="a",
                model=model,
                device=device,
            )
            # Pre-load the voice pack so the first request has no voice-load
            # latency and the pack stays resident in memory.
            pipeline.load_voice(self._settings.kokoro_voice)
            self._model = model
            self._pipeline = pipeline

    def synthesize(self, text: str) -> SynthResult:
        """Synthesize one chunk and return WAV bytes plus word timestamps."""
        self.load()
        pipeline = self._pipeline
        if pipeline is None or self._model is None:  # pragma: no cover
            raise RuntimeError("Kokoro engine failed to initialize")

        import torch

        results = list(
            pipeline(
                text,
                voice=self._settings.kokoro_voice,
                speed=1.0,
                split_pattern=None,
            )
        )
        audios = [r.audio for r in results if r.audio is not None]
        if not audios:
            raise RuntimeError("Kokoro produced no audio for chunk")
        audio = (
            torch.cat(audios)
            if len(audios) > 1
            else audios[0]
        )
        sample_rate = self._settings.kokoro_sample_rate
        wav_bytes = float32_to_wav(audio.cpu().numpy(), sample_rate)

        tokens: list[SpokenToken] = []
        offset = 0.0
        for result in results:
            if result.tokens:
                for token in result.tokens:
                    if token.start_ts is not None and token.end_ts is not None:
                        tokens.append(
                            SpokenToken(
                                text=token.text or "",
                                start=token.start_ts + offset,
                                end=token.end_ts + offset,
                            )
                        )
            if result.audio is not None:
                offset += result.audio.shape[0] / sample_rate

        return SynthResult(
            wav_bytes=wav_bytes,
            tokens=tokens,
            duration_seconds=offset,
            sample_rate=sample_rate,
        )

    def describe(self) -> dict:
        return {
            "engine": "kokoro",
            "repo_id": self._settings.kokoro_repo_id,
            "voice": self._settings.kokoro_voice,
            "device": (
                str(self._model.device) if self._model is not None else "not-loaded"
            ),
            "loaded": self.is_loaded(),
            "sample_rate": self._settings.kokoro_sample_rate,
        }
