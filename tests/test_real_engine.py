"""Full-stack test with the real Kokoro model.

Skipped unless `RUN_REAL_MODEL=1` (and torch/kokoro are installed), because it
downloads model weights and takes tens of seconds on CPU:

    RUN_REAL_MODEL=1 python -m pytest tests/test_real_engine.py -q
"""

from __future__ import annotations

import os
import tempfile
import time

import pytest

pytest.importorskip("kokoro")

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_REAL_MODEL") != "1",
    reason="set RUN_REAL_MODEL=1 to run real-model tests",
)


def test_real_server_lifecycle():
    from fastapi.testclient import TestClient

    from app import create_app
    from utils.config import Settings

    settings = Settings(
        kokoro_preload=True,
        audio_dir=tempfile.mkdtemp(prefix="tts_real_audio_"),
        prefetch_chunks=2,
        max_concurrent_generations=1,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/session",
            json={
                "text": "Hello world. This is a quick real engine test. "
                "The words should align to their timestamps."
            },
        )
        assert response.status_code == 201, response.text
        payload = response.json()
        session_id = payload["sessionId"]
        chunk = payload["chunks"][0]

        deadline = time.time() + 180
        while time.time() < deadline:
            status = client.get(f"/session/{session_id}").json()
            if status["counts"]["ready"] >= 1:
                break
            time.sleep(1)
        else:
            raise AssertionError("Timed out waiting for real chunk generation")

        metadata = client.get(f"/tts/chunk/{chunk['chunkId']}")
        assert metadata.status_code == 200, metadata.text
        body = metadata.json()
        assert body["status"] == "ready"
        assert body["duration"] is not None and body["duration"] > 0
        assert len(body["words"]) == chunk["wordCount"]
        assert body["words"][0]["originalStart"] == 0

        audio = client.get(f"/tts/chunk/{chunk['chunkId']}/audio")
        assert audio.status_code == 200
        assert audio.headers["content-type"] == "audio/wav"
        assert len(audio.content) > 44

        cancelled = client.post(f"/session/{session_id}/cancel")
        assert cancelled.status_code == 200
