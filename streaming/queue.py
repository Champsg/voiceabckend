"""Per-session asynchronous TTS generation queue.

Design goals:
* only a small lookahead window of chunks is generated per session
  (memory-friendly for 100k+ word documents),
* generation happens in the background while the client plays earlier chunks,
* a global semaphore limits simultaneous generations across all sessions,
* failed chunks are retried with exponential backoff,
* sessions can be cancelled and expire after a TTL.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from streaming.events import EventBus
from tts.alignment import SpokenToken, WordTiming, align_timings
from tts.chunker import Chunk, WordSpan
from tts.model import KokoroEngine, SynthResult
from utils.config import Settings


logger = logging.getLogger(__name__)


@dataclass
class ChunkState:
    chunk_id: str
    sequence: int
    text: str
    text_start: int
    text_end: int
    word_start_index: int
    words: tuple[WordSpan, ...]
    status: str = "pending"  # pending | generating | ready | error | skipped | cancelled
    audio_path: str | None = None
    duration: float | None = None
    timings: list[WordTiming] = field(default_factory=list)
    error: str | None = None
    attempts: int = 0

    def to_summary(self) -> dict:
        return {
            "chunkId": self.chunk_id,
            "sequence": self.sequence,
            "textStart": self.text_start,
            "textEnd": self.text_end,
            "wordStartIndex": self.word_start_index,
            "wordCount": len(self.words),
            "status": self.status,
        }


@dataclass
class SessionState:
    session_id: str
    text: str
    voice: str
    chunks: list[ChunkState]
    total_words: int
    created_at: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + 3600)
    status: str = "active"  # active | cancelled | expired
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    generation_task: asyncio.Task | None = None
    position_sequence: int = 0
    prefetch_count: int = 4

    @property
    def chunks_by_sequence(self) -> dict[int, ChunkState]:
        return {c.sequence: c for c in self.chunks}

    def counts(self) -> dict:
        ready = sum(1 for c in self.chunks if c.status == "ready")
        generating = sum(1 for c in self.chunks if c.status == "generating")
        failed = sum(1 for c in self.chunks if c.status == "error")
        skipped = sum(1 for c in self.chunks if c.status == "skipped")
        return {
            "total": len(self.chunks),
            "ready": ready,
            "generating": generating,
            "failed": failed,
            "skipped": skipped,
            "pending": len(self.chunks) - ready - generating - failed - skipped,
        }


class GenerationManager:
    """Owns sessions, their chunk queues, and the shared generation pool."""

    def __init__(self, engine: KokoroEngine, settings: Settings, bus: EventBus):
        self._engine = engine
        self._settings = settings
        self._bus = bus
        self._sessions: dict[str, SessionState] = {}
        self._sem = asyncio.Semaphore(settings.max_concurrent_generations)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, settings.max_concurrent_generations),
            thread_name_prefix="kokoro",
        )

    # ------------------------------------------------------------------ API

    def create_session(
        self,
        session_id: str,
        text: str,
        voice: str,
        chunks: list[Chunk],
        start_at_word: int = 0,
    ) -> SessionState:
        if len(self._sessions) >= self._settings.max_sessions:
            raise RuntimeError("Server is at maximum session capacity")
        states = [
            ChunkState(
                chunk_id=f"{session_id}_{c.sequence:05d}",
                sequence=c.sequence,
                text=c.text,
                text_start=c.text_start,
                text_end=c.text_end,
                word_start_index=c.word_start_index,
                words=c.words,
            )
            for c in chunks
        ]
        state = SessionState(
            session_id=session_id,
            text=text,
            voice=voice,
            chunks=states,
            total_words=sum(len(c.words) for c in chunks),
            expires_at=time.time() + self._settings.session_ttl_seconds,
            position_sequence=self._sequence_for_word(states, start_at_word),
        )
        for chunk in states:
            if chunk.sequence < state.position_sequence:
                chunk.status = "skipped"
        self._sessions[session_id] = state
        state.generation_task = asyncio.create_task(
            self._run_session(state), name=f"session-{session_id}"
        )
        return state

    def get_session(self, session_id: str) -> SessionState | None:
        state = self._sessions.get(session_id)
        if state is None:
            return None
        if state.expires_at < time.time() and state.status == "active":
            state.status = "expired"
            self._cancel_session(state, publish=False)
        return self._sessions.get(session_id)

    def get_chunk(self, session_id: str, chunk_id: str) -> ChunkState | None:
        state = self.get_session(session_id)
        if state is None:
            return None
        return next((c for c in state.chunks if c.chunk_id == chunk_id), None)

    async def cancel_session(self, session_id: str) -> bool:
        state = self._sessions.get(session_id)
        if state is None:
            return False
        self._cancel_session(state, publish=True)
        return True

    def _cancel_session(self, state: SessionState, publish: bool) -> None:
        state.status = "cancelled"
        state.cancelled.set()
        task = state.generation_task
        if task is not None and not task.done():
            task.cancel()
        for chunk in state.chunks:
            if chunk.status in {"pending", "generating"}:
                chunk.status = "cancelled"
        if publish:
            asyncio.create_task(
                self._bus.publish(
                    state.session_id,
                    {"type": "cancelled", "sessionId": state.session_id},
                )
            )

    def update_position(self, session_id: str, sequence: int) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            return
        state.position_sequence = max(0, sequence)
        state.expires_at = time.time() + self._settings.session_ttl_seconds
        for chunk in state.chunks:
            if chunk.sequence >= sequence and chunk.status == "skipped":
                # Jumping backwards: re-enable chunks that were skipped so the
                # worker can (re)generate them.
                chunk.status = "pending"
                chunk.error = None
                chunk.attempts = 0
            elif chunk.sequence < sequence and chunk.status == "pending":
                chunk.status = "skipped"
        if state.generation_task is None or state.generation_task.done():
            state.generation_task = asyncio.create_task(
                self._run_session(state), name=f"session-{session_id}"
            )

    def update_prefetch(self, session_id: str, count: int) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            return
        state.prefetch_count = max(1, min(count, 50))
        state.expires_at = time.time() + self._settings.session_ttl_seconds

    def prune_audio(self, session_id: str, before_sequence: int) -> int:
        """Delete cached audio for chunks before ``before_sequence``."""
        state = self._sessions.get(session_id)
        if state is None:
            return 0
        removed = 0
        for chunk in state.chunks:
            if (
                chunk.sequence < before_sequence
                and chunk.audio_path
                and chunk.status == "ready"
            ):
                try:
                    os.remove(chunk.audio_path)
                    removed += 1
                except FileNotFoundError:
                    pass
                chunk.audio_path = None
        return removed

    def destroy_session(self, session_id: str) -> bool:
        state = self._sessions.pop(session_id, None)
        if state is None:
            return False
        self._cancel_session(state, publish=False)
        audio_dir = Path(self._settings.audio_dir) / session_id
        try:
            import shutil

            shutil.rmtree(audio_dir, ignore_errors=True)
        except Exception:  # pragma: no cover
            logger.exception("Failed to remove audio dir for %s", session_id)
        return True

    async def expire_old_sessions(self) -> None:
        """Janitor: cancel and release sessions past their TTL."""
        now = time.time()
        for session_id in list(self._sessions):
            state = self._sessions.get(session_id)
            if state is None:
                continue
            if state.status == "active" and state.expires_at < now:
                logger.info("Expiring session %s", session_id)
                self.destroy_session(session_id)

    def reset_all(self) -> int:
        """Cancel all active sessions and clear cached audio files."""
        cleared = 0
        for session_id in list(self._sessions):
            if self.destroy_session(session_id):
                cleared += 1
        audio_root = Path(self._settings.audio_dir)
        if audio_root.exists():
            import shutil

            for entry in audio_root.iterdir():
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
        return cleared

    async def shutdown(self) -> None:
        for session_id in list(self._sessions):
            self.destroy_session(session_id)
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ----------------------------------------------------------- internals

    @staticmethod
    def _sequence_for_word(states: list[ChunkState], word_index: int) -> int:
        if word_index <= 0 or not states:
            return 0
        for chunk in states:
            end = chunk.word_start_index + len(chunk.words)
            if word_index < end:
                return chunk.sequence
        return states[-1].sequence if states else 0

    def _next_chunk_to_generate(self, state: SessionState) -> ChunkState | None:
        window_end = state.position_sequence + state.prefetch_count
        # Priority 1: Pending chunks in immediate lookahead window
        for chunk in state.chunks:
            if chunk.sequence < state.position_sequence:
                continue
            if chunk.sequence > window_end:
                break
            if chunk.status == "pending":
                return chunk

        # Priority 2: Continue generating all remaining upcoming chunks in the document
        for chunk in state.chunks:
            if chunk.sequence > window_end and chunk.status == "pending":
                return chunk

        # Priority 3: Any earlier pending chunks (e.g. if user jumped backwards or skipped earlier)
        for chunk in state.chunks:
            if chunk.status == "pending":
                return chunk

        return None

    async def _run_session(self, state: SessionState) -> None:
        """Schedule up to ``max_concurrent_generations`` chunks in parallel.

        Chunks are stored and published as soon as each one finishes; the
        client buffers any that arrive slightly out of order. Parallel
        generation keeps the playback buffer filled on CPU-only servers.
        """
        session_id = state.session_id
        in_flight: set[asyncio.Task] = set()
        try:
            while not state.cancelled.is_set():
                if state.expires_at < time.time():
                    break

                if in_flight:
                    _, in_flight = await asyncio.wait(
                        in_flight,
                        timeout=0,
                        return_when=asyncio.FIRST_COMPLETED,
                    )

                chunk = self._next_chunk_to_generate(state)
                if chunk is not None and len(in_flight) < self._settings.max_concurrent_generations:
                    in_flight.add(
                        asyncio.create_task(
                            self._generate_one(state, chunk),
                            name=f"chunk-{chunk.chunk_id}",
                        )
                    )
                    continue

                if in_flight:
                    # Capacity or window is full: wait for a generation to
                    # finish before scheduling more.
                    await asyncio.wait(
                        in_flight, timeout=0.25, return_when=asyncio.FIRST_COMPLETED
                    )
                    continue

                counts = state.counts()
                if counts["pending"] == 0 and counts["generating"] == 0:
                    break
                await asyncio.sleep(0.25)
        except asyncio.CancelledError:
            state.status = "cancelled"
            for task in in_flight:
                task.cancel()
            if in_flight:
                await asyncio.gather(*in_flight, return_exceptions=True)
            raise
        except Exception:  # noqa: BLE001 - session-scoped failure
            logger.exception("Session %s worker crashed", session_id)
            state.status = "error"
            for task in in_flight:
                task.cancel()
            await self._bus.publish(
                session_id,
                {"type": "error", "message": "Session generation failed"},
            )
        finally:
            state.generation_task = None

    async def _generate_one(self, state: SessionState, chunk: ChunkState) -> None:
        """Generate, store and publish one chunk (with retries)."""
        session_id = state.session_id
        try:
            async with self._sem:
                if state.cancelled.is_set():
                    chunk.status = "cancelled"
                    return
                chunk.status = "generating"
                await self._bus.publish(
                    session_id,
                    {
                        "type": "chunk_started",
                        "chunkId": chunk.chunk_id,
                        "sequence": chunk.sequence,
                    },
                )
                result: SynthResult | None = None
                for _ in range(self._settings.generation_retries + 1):
                    try:
                        result = await asyncio.get_running_loop().run_in_executor(
                            self._executor, self._engine.synthesize, chunk.text
                        )
                        break
                    except asyncio.CancelledError:
                        chunk.status = "cancelled"
                        raise
                    except Exception as exc:  # noqa: BLE001 - retry below
                        chunk.attempts += 1
                        chunk.status = "error"
                        chunk.error = str(exc)
                        logger.exception("Chunk %s generation failed", chunk.chunk_id)
                        retryable = chunk.attempts <= self._settings.generation_retries
                        await self._bus.publish(
                            session_id,
                            {
                                "type": "chunk_error",
                                "chunkId": chunk.chunk_id,
                                "sequence": chunk.sequence,
                                "message": str(exc),
                                "retryable": retryable,
                            },
                        )
                        if not retryable:
                            return
                        # Keep the chunk marked "generating" so the worker does
                        # not re-schedule it while this task backs off.
                        await asyncio.sleep(min(2**chunk.attempts, 8))
                if result is None:
                    return

            self._store_chunk(state, chunk, result)
            await self._bus.publish(
                session_id,
                {
                    "type": "chunk_ready",
                    "chunkId": chunk.chunk_id,
                    "sequence": chunk.sequence,
                    "duration": chunk.duration,
                },
            )
            await self._bus.publish(
                session_id, {"type": "progress", **state.counts()}
            )
        except asyncio.CancelledError:
            chunk.status = "cancelled"
            raise
        except Exception:  # noqa: BLE001 - single-chunk failure
            logger.exception("Chunk %s crashed", chunk.chunk_id)
            chunk.status = "error"
            chunk.error = "generation failed"
            await self._bus.publish(
                session_id,
                {
                    "type": "chunk_error",
                    "chunkId": chunk.chunk_id,
                    "sequence": chunk.sequence,
                    "message": "generation failed",
                    "retryable": False,
                },
            )

    def _store_chunk(
        self, state: SessionState, chunk: ChunkState, result: SynthResult
    ) -> None:
        audio_dir = Path(self._settings.audio_dir) / state.session_id
        audio_dir.mkdir(parents=True, exist_ok=True)
        audio_path = audio_dir / f"chunk_{chunk.sequence:05d}.wav"
        audio_path.write_bytes(result.wav_bytes)
        chunk.audio_path = str(audio_path)
        chunk.duration = result.duration_seconds
        chunk.timings = align_timings(
            list(chunk.words), result.tokens, result.duration_seconds
        )
        chunk.status = "ready"
