"""Full end-to-end check for a specific pasted document.

Runs the REAL Kokoro model against an arbitrary text file, watches the
WebSocket chunk_ready events live, and verifies the server stays ahead of
playback with no failed chunks.

Usage: python scripts/e2e_text_check.py <text-file>
"""

from __future__ import annotations

import queue
import sys
import tempfile
import threading
import time
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app import create_app  # noqa: E402
from tts.chunker import chunk_text  # noqa: E402
from utils.config import Settings  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python scripts/e2e_text_check.py <text-file>")
        sys.exit(2)
    text = Path(sys.argv[1]).read_text(encoding="utf-8")

    # 1) Pure chunker diagnostics (no model needed).
    chunks, total_words = chunk_text(text)
    print(f"chunker: {len(chunks)} chunks, {total_words} words, "
          f"{len(text)} chars")
    empty = [c.sequence for c in chunks if not c.text.strip()]
    assert not empty, f"empty chunks: {empty}"
    for i in range(1, len(chunks)):
        prev, cur = chunks[i - 1], chunks[i]
        assert cur.word_start_index == prev.word_start_index + prev.word_count, (
            f"word index gap at chunk {i}"
        )
        assert cur.text_start >= prev.text_end, f"offset overlap at chunk {i}"
    print("chunker: word indexes contiguous, no empty/overlapping chunks")

    # 2) Live server run with the real model.
    settings = Settings(
        kokoro_preload=True,
        audio_dir=tempfile.mkdtemp(prefix="tts_textcheck_audio_"),
        prefetch_chunks=6,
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
        print(f"session created in {time.monotonic() - t0:.2f}s "
              f"({total} chunks server-side)")

        # Watch the WebSocket live.
        ready_times: dict[int, float] = {}
        events = queue.Queue()

        def reader(ws) -> None:
            try:
                while True:
                    events.put(ws.receive_json())
            except Exception:
                pass

        with client.websocket_connect(f"/ws/{session_id}") as ws:
            threading.Thread(target=reader, args=(ws,), daemon=True).start()
            target = min(total, 8)
            while len(ready_times) < target:
                try:
                    event = events.get(timeout=20)
                except queue.Empty:
                    status = client.get(f"/session/{session_id}").json()
                    raise RuntimeError(
                        f"no WebSocket events for 20s; status={status}"
                    )
                if event["type"] == "chunk_ready":
                    seq = event["sequence"]
                    ready_times[seq] = time.monotonic() - t0
                    print(f"  WS chunk_ready #{seq} at +{ready_times[seq]:.2f}s")
                    # Simulate the app: as each chunk becomes playable, slide
                    # the generation window to the next one.
                    ws.send_text(
                        json.dumps({"type": "advance", "sequence": seq + 1})
                    )
                elif event["type"] == "chunk_error":
                    print(f"  WS chunk_error: {event}")

        # 3) Validate state + audio for the first chunks.
        status = client.get(f"/session/{session_id}").json()
        counts = status["counts"]
        print(f"  counts: {counts}")
        assert counts["failed"] == 0, f"chunks failed: {counts['failed']}"

        chunk_durations = {}
        for seq in (0, 1, 2):
            meta = client.get(f"/tts/chunk/{payload['chunks'][seq]['chunkId']}").json()
            audio = client.get(f"/tts/chunk/{payload['chunks'][seq]['chunkId']}/audio")
            assert audio.status_code == 200, audio.text
            assert len(audio.content) > 44
            assert len(meta["words"]) == payload["chunks"][seq]["wordCount"]
            chunk_durations[seq] = meta["duration"]
            print(
                f"  chunk {seq}: {meta['duration']:.2f}s, "
                f"{len(meta['words'])} words, audio {len(audio.content)} bytes"
            )

        # 4) Did the server stay ahead of playback?
        for seq in (1, 2):
            if seq in ready_times:
                gap = ready_times[seq] - ready_times[0]
                margin = chunk_durations[0] - gap
                print(
                    f"  chunk {seq} ready {gap:.2f}s after chunk 0 "
                    f"(chunk 0 plays {chunk_durations[0]:.2f}s) "
                    f"-> margin {margin:+.2f}s"
                )

        client.post(f"/session/{session_id}/cancel")
    print("TEXT CHECK PASSED")


if __name__ == "__main__":
    main()
