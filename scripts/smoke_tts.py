"""End-to-end smoke test for the real Kokoro engine.

Usage (after installing requirements.txt):
    python scripts/smoke_tts.py

Prints the generated chunk's duration, spoken-word timestamps and the aligned
word timings for the original text.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tts.alignment import align_timings  # noqa: E402
from tts.chunker import WordSpan, chunk_text  # noqa: E402
from tts.model import KokoroEngine  # noqa: E402
from utils.config import Settings  # noqa: E402


def main() -> None:
    text = (
        "The solar system contains the Sun and eight planets. "
        "Mercury is the closest planet to the Sun, and Venus is the hottest. "
        "Earth is the only world known to host life."
    )
    engine = KokoroEngine(Settings())
    result = engine.synthesize(text)

    print(f"Audio duration: {result.duration_seconds:.2f}s")
    print(f"WAV bytes: {len(result.wav_bytes)}")
    print(f"Spoken tokens: {len(result.tokens)}")
    for token in result.tokens[:8]:
        print(f"  {token.text!r:12} {token.start:6.3f} -> {token.end:6.3f}")

    chunks, total = chunk_text(text)
    chunk = chunks[0]
    timings = align_timings(
        list(chunk.words), result.tokens, result.duration_seconds
    )
    print(f"Aligned timings: {len(timings)} words (global index -> start/end)")
    for timing in timings[:8]:
        print(
            f"  #{timing.index:2d} {timing.word!r:12} "
            f"{timing.start:6.3f} -> {timing.end:6.3f} "
            f"offsets [{timing.original_start}:{timing.original_end}]"
        )

    assert result.duration_seconds > 0
    assert len(result.tokens) > 0
    assert len(timings) == len(chunk.words)
    assert timings[-1].end <= result.duration_seconds + 0.05
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
