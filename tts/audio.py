"""Audio encoding helpers."""

from __future__ import annotations

import io
import wave

import numpy as np


def float32_to_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    """Encode a float32 mono signal in [-1, 1] as 16-bit PCM WAV bytes."""
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {audio.shape}")
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()
