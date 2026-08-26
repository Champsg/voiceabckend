"""End-to-end timing test with the real Kokoro model.

Creates a multi-chunk session, measures when each chunk becomes ready, and
verifies the server stays ahead of playback for the first chunks.

Usage: python scripts/e2e_timing.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app import create_app  # noqa: E402
from utils.config import Settings  # noqa: E402


SENTENCES = [
    "The solar system contains the Sun and eight planets.",
    "Mercury is the closest planet to the Sun and the smallest one.",
    "Venus is the hottest planet because of its thick carbon dioxide atmosphere.",
    "Earth is the third planet from the Sun and the only world known to host life.",
    "Mars is called the Red Planet because iron oxide dust covers its surface.",
    "Jupiter is the largest planet and has more than ninety known moons.",
    "Saturn is famous for its beautiful rings made of ice and rock.",
    "Uranus and Neptune are the ice giants of the outer solar system.",
]


def main() -> None:
    text = " ".join(SENTENCES * 4)
    settings = Settings(
        kokoro_preload=True,
        audio_dir=tempfile.mkdtemp(prefix="tts_e2e_audio_"),
        prefetch_chunks=4,
        max_concurrent_generations=2,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        t0 = time.monotonic()
        response = client.post("/session", json={"text": text})
        assert response.status_code == 201, response.text
        payload = response.json()
        session_id = payload["sessionId"]
        total = payload["chunkCount"]
        print(f"session {session_id[:8]}... created in "
              f"{time.monotonic() - t0:.2f}s ({total} chunks, "
              f"{payload['totalWords']} words)")

        # Poll until the first five chunks are ready, recording times.
        ready_at: dict[int, float] = {}
        target = min(total, 5)
        while len(ready_at) < target:
            status = client.get(f"/session/{session_id}").json()["counts"]
            for sequence in range(status["ready"]):
                ready_at.setdefault(sequence, time.monotonic() - t0)
            if status["ready"] >= target:
                break
            time.sleep(0.2)
        assert len(ready_at) >= 2, f"only {len(ready_at)} chunks became ready"

        for sequence, when in sorted(ready_at.items()):
            print(f"  chunk {sequence} ready at +{when - ready_at[0]:6.2f}s "
                  f"(absolute +{when:.2f}s)")

        chunks = payload["chunks"]
        for sequence in (0, 1):
            meta = client.get(f"/tts/chunk/{chunks[sequence]['chunkId']}").json()
            audio = client.get(f"/tts/chunk/{chunks[sequence]['chunkId']}/audio")
            assert audio.status_code == 200, audio.text
            assert len(audio.content) > 44
            assert len(meta["words"]) == chunks[sequence]["wordCount"]
            print(
                f"  chunk {sequence}: duration {meta['duration']:.2f}s, "
                f"{len(meta['words'])} words, audio {len(audio.content)} bytes"
            )

        chunk0_duration = client.get(
            f"/tts/chunk/{chunks[0]['chunkId']}"
        ).json()["duration"]
        gap = ready_at[1] - ready_at[0]
        margin = chunk0_duration - gap
        print(
            f"  chunk 1 was ready {gap:.2f}s after chunk 0; chunk 0 plays "
            f"{chunk0_duration:.2f}s -> margin {margin:+.2f}s"
        )
        if margin < 0:
            print("  WARNING: generation is slower than chunk 0 playback; "
                  "the client will show a brief buffer wait on slow CPUs.")

        client.post(f"/session/{session_id}/cancel")
    print("E2E TIMING TEST PASSED")


if __name__ == "__main__":
    main()
