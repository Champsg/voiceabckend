"""Sentence-aware chunking of very large documents.

The chunker never sends an entire document to the TTS model. It splits the
text into manageable chunks that:

* preserve sentence boundaries whenever possible,
* only cut mid-sentence as a last resort for extremely long sentences,
* retain exact character offsets back into the user's original text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from utils.text import WORD_RE, count_words, word_spans


_SENTENCE_END_RE = re.compile(r"""[.!?…\u3002\uff01\uff1f]+["'\u201d\u2019)]*""")
_CLAUSE_SPLIT_RE = re.compile(r"[,;:\uff0c\uff1b\uff1a]\s*")
_PARAGRAPH_BREAK_RE = re.compile(r"\r?\n\s*\r?\n")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class WordSpan:
    """A word within the original document (absolute character offsets)."""

    word: str
    start: int
    end: int


@dataclass(frozen=True)
class Chunk:
    """A TTS chunk with its position inside the original document."""

    sequence: int
    text: str
    text_start: int
    text_end: int
    word_start_index: int
    words: tuple[WordSpan, ...]

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def text_len(self) -> int:
        return self.text_end - self.text_start


def _split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character offsets of sentences (end exclusive)."""
    sentences: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_END_RE.finditer(text):
        end = match.end()
        # Require a whitespace (or EOF) after Latin sentence-final punctuation so
        # abbreviations such as "Dr." or "e.g." are not treated as boundaries.
        # Asian fullwidth punctuation (。！？) inherently marks sentence ends without spaces.
        has_asian_end = any(ch in match.group(0) for ch in ("\u3002", "\uff01", "\uff1f"))
        if not has_asian_end and end < len(text) and not text[end].isspace():
            continue
        sentences.append((cursor, end))
        cursor = end
        # Skip all whitespace (including newlines) so sentence units start at
        # the first non-whitespace character. Any newline in the gap then
        # signals a paragraph break between two units.
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
    if cursor < len(text):
        sentences.append((cursor, len(text)))
    return sentences


def _has_paragraph_break(text: str, prev_end: int, next_start: int) -> bool:
    return bool(_PARAGRAPH_BREAK_RE.search(text, prev_end, next_start)) or (
        "\n" in text[prev_end:next_start]
    )


def _split_long_sentence(
    text: str, start: int, end: int, max_chars: int
) -> list[tuple[int, int]]:
    """Split one very long sentence into pieces.

    Prefers clause boundaries (comma/semicolon/colon), then falls back to a
    hard split on a word boundary.
    """
    pieces: list[tuple[int, int]] = []
    segment_start = start
    while segment_start < end:
        if end - segment_start <= max_chars:
            pieces.append((segment_start, end))
            break
        target = segment_start + max_chars
        best: int | None = None
        # Prefer the clause split nearest the target.
        for m in _CLAUSE_SPLIT_RE.finditer(text, segment_start, end):
            if m.start() > target:
                break
            best = m.start()
        if best is None:
            # No clause boundary before the target: break at a word boundary.
            window = text[segment_start:target]
            ws = list(_WHITESPACE_RE.finditer(window))
            best = segment_start + (ws[-1].start() if ws else target)
            if best <= segment_start:
                best = target
        pieces.append((segment_start, best))
        segment_start = best
    return pieces


def chunk_text(
    text: str,
    chunk_max_chars: int = 340,
    first_chunk_max_chars: int = 240,
    chunk_max_words: int = 55,
) -> tuple[list[Chunk], int]:
    """Chunk ``text`` and return (chunks, total_word_count).

    Chunk 0 is deliberately smaller so the first audio can be generated and
    played back very quickly. Subsequent chunks use ``chunk_max_chars``.
    """
    # Absolute (document-wide) word spans.
    original_words = word_spans(text)
    total_words = len(original_words)
    original_word_offsets = [(s, e, w) for s, e, w in original_words]
    sentences: list[tuple[int, int]] = []
    for start, end in _split_sentences(text):
        if end - start > chunk_max_chars:
            sentences.extend(_split_long_sentence(text, start, end, chunk_max_chars))
        else:
            sentences.append((start, end))

    units: list[tuple[int, int]] = []
    for start, end in sentences:
        if start < end:
            units.append((start, end))

    chunks: list[Chunk] = []
    current: list[tuple[int, int]] = []
    current_chars = 0
    current_words = 0
    max_chars = first_chunk_max_chars
    word_cursor = 0

    def word_index_for_offset(offset: int) -> int:
        """First global word index whose start offset is >= ``offset``."""
        lo, hi = 0, len(original_word_offsets)
        while lo < hi:
            mid = (lo + hi) // 2
            if original_word_offsets[mid][0] < offset:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def flush() -> None:
        nonlocal current, current_chars, current_words, max_chars, word_cursor
        if not current:
            return
        chunk_start = current[0][0]
        chunk_end = current[-1][1]
        # Trim leading/trailing whitespace from the TTS text but keep absolute
        # offsets pointing at the first/last real character.
        raw = text[chunk_start:chunk_end]
        left = len(raw) - len(raw.lstrip())
        right = len(raw) - len(raw.rstrip())
        chunk_text_start = chunk_start + left
        chunk_text_end = chunk_end - right
        chunk_words = tuple(
            WordSpan(w, s, e)
            for s, e, w in original_word_offsets
            if chunk_text_start <= s < chunk_text_end
        )
        if not chunk_words:
            # Pure-whitespace/punctuation run: skip it so the chunk list maps
            # 1:1 to displayable content.
            current = []
            current_chars = 0
            current_words = 0
            return
        word_start = word_index_for_offset(chunk_words[0].start)
        word_cursor = max(word_cursor, word_start)
        chunks.append(
            Chunk(
                sequence=len(chunks),
                text=text[chunk_text_start:chunk_text_end],
                text_start=chunk_text_start,
                text_end=chunk_text_end,
                word_start_index=word_cursor,
                words=chunk_words,
            )
        )
        word_cursor += len(chunk_words)
        current = []
        current_chars = 0
        current_words = 0
        max_chars = chunk_max_chars

    for start, end in units:
        unit_chars = len(text[start:end].strip())
        unit_words = count_words(text[start:end])
        if current:
            break_between = _has_paragraph_break(text, current[-1][1], start)
            if (
                break_between
                or current_chars + unit_chars > max_chars
                or current_words + unit_words > chunk_max_words
            ):
                flush()
        current.append((start, end))
        current_chars += unit_chars
        current_words += unit_words
    flush()

    return chunks, total_words
