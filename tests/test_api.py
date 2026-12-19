"""API smoke tests using a fake TTS engine (no torch/kokoro required)."""

from __future__ import annotations

import time
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app import create_app
from tts.alignment import SpokenToken
from tts.audio import float32_to_wav
from tts.model import SynthResult
from utils.config import Settings


SAMPLE_TEXT = (
    "The solar system contains the Sun and eight planets. "
    "Mercury is the closest planet to the Sun. "
    "Venus is the hottest planet in the solar system. "
    "Earth is the third planet from the Sun and the only one known to host life. "
    "Mars is called the Red Planet because of its rusty surface. "
    "Jupiter is the largest planet in the solar system. "
    "Saturn is famous for its beautiful rings. "
    "Uranus and Neptune are the ice giants of the outer solar system."
)


class FakeEngine:
    """Synthesizes silence with one token per word for API tests."""

    def load(self) -> None:
        return None

    def is_loaded(self) -> bool:
        return True

    def describe(self) -> dict:
        return {"engine": "fake", "loaded": True}

    def synthesize(self, text: str) -> SynthResult:
        words = [w for w in text.replace("\n", " ").split() if w]
        sample_rate = 24000
        duration = 0.5
        audio = np.zeros(int(sample_rate * duration), dtype=np.float32)
        tokens = []
        step = duration / max(1, len(words))
        for i, word in enumerate(words):
            tokens.append(
                SpokenToken(
                    text=word,
                    start=round(i * step, 4),
                    end=round((i + 1) * step, 4),
                )
            )
        return SynthResult(
            wav_bytes=float32_to_wav(audio, sample_rate),
            tokens=tokens,
            duration_seconds=duration,
            sample_rate=sample_rate,
        )


def _make_app(**overrides) -> TestClient:
    overrides.setdefault("audio_dir", tempfile.mkdtemp(prefix="tts_test_audio_"))
    settings = Settings(**overrides)
    app = create_app(settings)
    fake = FakeEngine()
    app.state.engine = fake
    app.state.manager._engine = fake  # noqa: SLF001
    return TestClient(app)


def _wait_for_ready(client: TestClient, session_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/session/{session_id}")
        assert response.status_code == 200, response.text
        status = response.json()
        if status["counts"]["ready"] >= 1:
            return status
        time.sleep(0.1)
    raise AssertionError("Timed out waiting for first chunk")


def test_health():
    client = _make_app(kokoro_preload=False)
    with client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert response.json()["model"]["engine"] == "fake"


def test_create_session_and_first_chunk():
    client = _make_app(kokoro_preload=False)
    with client:
        response = client.post("/session", json={"text": SAMPLE_TEXT})
        assert response.status_code == 201, response.text
        payload = response.json()
        assert payload["sessionId"]
        assert payload["totalWords"] == len(SAMPLE_TEXT.split())
        assert payload["chunkCount"] >= 1
        assert payload["chunks"][0]["sequence"] == 0

        status = _wait_for_ready(client, payload["sessionId"])
        assert status["counts"]["ready"] >= 1

        chunk = payload["chunks"][0]
        meta = client.get(f"/tts/chunk/{chunk['chunkId']}")
        assert meta.status_code == 200, meta.text
        metadata = meta.json()
        assert metadata["status"] == "ready"
        assert metadata["duration"] == 0.5
        assert len(metadata["words"]) == chunk["wordCount"]
        assert metadata["words"][0]["word"].lower() == "the"
        assert metadata["words"][0]["originalStart"] == 0
        assert metadata["audioUrl"]

        audio = client.get(f"/tts/chunk/{chunk['chunkId']}/audio")
        assert audio.status_code == 200
        assert audio.headers["content-type"] == "audio/wav"
        assert len(audio.content) > 44

        cancelled = client.post(f"/session/{payload['sessionId']}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["cancelled"] is True


def test_chunk_pagination():
    client = _make_app(kokoro_preload=False)
    with client:
        response = client.post("/session", json={"text": SAMPLE_TEXT})
        session_id = response.json()["sessionId"]
        page1 = client.get(f"/session/{session_id}/chunks?offset=0&limit=1")
        assert page1.status_code == 200
        body = page1.json()
        assert len(body["chunks"]) == 1
        assert body["nextOffset"] == 1


def test_english_only_rejected():
    client = _make_app(kokoro_preload=False, strict_english=True)
    with client:
        response = client.post("/session", json={"text": "Bonjour le monde. Это тест."})
        assert response.status_code == 422
        assert "English" in response.json()["detail"]


def test_empty_text_rejected():
    client = _make_app(kokoro_preload=False)
    with client:
        response = client.post("/session", json={"text": "   "})
        assert response.status_code == 422


def test_auth_required():
    client = _make_app(
        kokoro_preload=False,
        auth_enabled=True,
        api_keys=("secret-key",),
    )
    with client:
        denied = client.post("/session", json={"text": SAMPLE_TEXT})
        assert denied.status_code == 401
        allowed = client.post(
            "/session",
            json={"text": SAMPLE_TEXT},
            headers={"Authorization": "Bearer secret-key"},
        )
        assert allowed.status_code == 201


def test_english_with_fullwidth_and_stray_chars_accepted():
    client = _make_app(kokoro_preload=False, strict_english=True)
    webnovel_text = (
        "Lin Sang took a deep look at the girl across from her， wondering who she was！ "
        "She wasn't very old， probably around eighteen or nineteen， tall and thin. "
        "Realizing that Lin Sang (林桑) was staring at her, the girl smiled."
    )
    with client:
        response = client.post("/session", json={"text": webnovel_text})
        assert response.status_code == 201
        payload = response.json()
        assert payload["sessionId"]
        assert payload["totalWords"] >= 20


def test_server_restart_clears_sessions_and_respects_auth():
    client = _make_app(
        kokoro_preload=False,
        auth_enabled=True,
        api_keys=("secret-key",),
    )
    headers = {"Authorization": "Bearer secret-key"}
    with client:
        assert client.post("/server/restart").status_code == 401
        created = client.post(
            "/session",
            json={"text": SAMPLE_TEXT},
            headers=headers,
        )
        assert created.status_code == 201
        assert client.get("/health").json()["activeSessions"] == 1

        restarted = client.post("/server/restart", headers=headers)
        assert restarted.status_code == 200
        body = restarted.json()
        assert body["restarted"] is True
        assert body["mode"] == "soft"
        assert body["clearedSessions"] == 1
        assert client.get("/health").json()["activeSessions"] == 0

