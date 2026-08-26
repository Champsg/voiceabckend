"""Map Kokoro's spoken-word timestamps back onto the original text.

Kokoro's ``KPipeline`` yields one token per spoken word with ``start_ts`` and
``end_ts`` produced by the model's duration predictor (real timing data, not an
even division of the audio). Those tokens are G2P-normalized, so we align them
to the words in the user's original text with a small dynamic-programming
sequence aligner, then fill any remaining gaps proportionally.
"""

from __future__ import annotations

from dataclasses import dataclass

from tts.chunker import WordSpan
from utils.text import candidate_forms, is_numeric_word, normalize_word

import re


_WORDISH_RE = re.compile(r"[A-Za-z0-9]")


@dataclass(frozen=True)
class SpokenToken:
    """One spoken word with timestamps (seconds, relative to the chunk)."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class WordTiming:
    """Timing of one original word."""

    word: str
    start: float
    end: float
    index: int
    original_start: int
    original_end: int


def _spoken_words(tokens: list[SpokenToken]) -> list[SpokenToken]:
    return [
        t
        for t in tokens
        if t.end > t.start and _WORDISH_RE.search(t.text or "")
    ]


def _align_dp(
    originals: list[WordSpan], spoken: list[SpokenToken]
) -> list[list[int]]:
    """Return, per original word, the list of matched spoken indexes."""

    n, m = len(originals), len(spoken)
    if n == 0:
        return []
    if m == 0:
        return [[] for _ in range(n)]

    inf = float("inf")
    max_run = 12  # maximum spoken tokens merged into one original word

    # cost[i][j][k]: spoken[j:k] (k exclusive) assigned to original i.
    # Precomputed lazily; a run is only valid for numeric words or expansions.
    def match_cost(i: int, j: int, k: int) -> float:
        run_len = k - j
        if run_len <= 0:
            return inf
        orig = originals[i]
        if run_len == 1:
            spoken_norm = normalize_word(spoken[j].text)
            if spoken_norm in candidate_forms(orig.word):
                return 0.0
            if is_numeric_word(orig.word) and re.search(r"[a-z]", spoken[j].text):
                return 0.0
            return inf
        # Multi-token run: only plausible for number expansions
        # ("123" -> "one hundred twenty three").
        if is_numeric_word(orig.word) and all(
            re.search(r"[a-z]", spoken[t].text) for t in range(j, k)
        ):
            return 0.0
        return inf

    # dp[i][j] = min cost using first i original words and first j spoken
    # tokens. back[i][j] describes where dp[i][j] came from:
    #   ("skip_orig", i-1, j), ("skip_spoken", i, j-1),
    #   ("match", i-1, k) with spoken k..j-1 matched to original i-1
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + 0.5  # spoken tokens skipped before any word
        back[0][j] = ("skip_spoken", 0, j - 1)

    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + 1.2  # original word never spoken
        back[i][0] = ("skip_orig", i - 1, 0)
        for j in range(1, m + 1):
            # Option 1: original word i-1 is skipped (not spoken).
            if dp[i - 1][j] + 1.2 < dp[i][j]:
                dp[i][j] = dp[i - 1][j] + 1.2
                back[i][j] = ("skip_orig", i - 1, j)
            # Option 2: spoken token j-1 is skipped.
            if dp[i][j - 1] + 0.5 < dp[i][j]:
                dp[i][j] = dp[i][j - 1] + 0.5
                back[i][j] = ("skip_spoken", i, j - 1)
            # Option 3: original word i-1 matches spoken k..j-1.
            for k in range(max(0, j - max_run), j):
                cost = match_cost(i - 1, k, j)
                if cost == inf:
                    continue
                if dp[i - 1][k] + cost < dp[i][j]:
                    dp[i][j] = dp[i - 1][k] + cost
                    back[i][j] = ("match", i - 1, k)

    # Backtrack.
    result: list[list[int]] = [[] for _ in range(n)]
    i, j = n, m
    while i > 0 or j > 0:
        move = back[i][j]
        if move is None:
            break
        kind, pi, pj = move
        if kind == "skip_orig":
            i = pi
        elif kind == "skip_spoken":
            j = pj
        else:
            for spoken_idx in range(pj, j):
                result[i - 1].append(spoken_idx)
            i, j = pi, pj
    for idx in range(n):
        result[idx].sort()
    return result


def _gap_fill(
    items: list[dict],
    unmatched: list[int],
    before_end: float | None,
    after_start: float | None,
    fallback_total: float,
) -> None:
    """Distribute a gap among unmatched words proportionally to length."""
    if not unmatched:
        return
    total_chars = sum(len(items[i]["span"].word) for i in unmatched)
    if total_chars == 0:
        return
    gap_start = before_end if before_end is not None else 0.0
    gap_end = after_start if after_start is not None else fallback_total
    gap = max(0.0, gap_end - gap_start)
    cursor = gap_start
    for i in unmatched:
        share = gap * (len(items[i]["span"].word) / total_chars)
        items[i]["start"] = cursor
        items[i]["end"] = cursor + share
        cursor += share


def align_timings(
    originals: list[WordSpan],
    tokens: list[SpokenToken],
    chunk_duration: float,
) -> list[WordTiming]:
    """Align spoken tokens to original words and produce word timings."""
    spoken = _spoken_words(tokens)
    n = len(originals)
    if n == 0:
        return []

    # Working array of (word, start, end) plus timing slots.
    items: list[dict] = [
        {
            "span": w,
            "start": None,
            "end": None,
            "matched": False,
        }
        for w in originals
    ]

    if spoken:
        matches = _align_dp(originals, spoken)
        for i, idxs in enumerate(matches):
            if not idxs:
                continue
            items[i]["start"] = spoken[idxs[0]].start
            items[i]["end"] = spoken[idxs[-1]].end
            items[i]["matched"] = True

    # Fill unmatched runs between anchors.
    i = 0
    while i < n:
        if items[i]["matched"]:
            i += 1
            continue
        run_start = i
        while i < n and not items[i]["matched"]:
            i += 1
        run_end = i  # exclusive
        before_end = None
        after_start = None
        j = run_start - 1
        while j >= 0 and not items[j]["matched"]:
            j -= 1
        if j >= 0:
            before_end = items[j]["end"]
        j = run_end
        while j < n and not items[j]["matched"]:
            j += 1
        if j < n:
            after_start = items[j]["start"]
        _gap_fill(items, list(range(run_start, run_end)), before_end, after_start, chunk_duration)

    # Any word still lacking timing (e.g., no spoken tokens at all) gets a
    # proportional slice of the chunk duration.
    for idx, item in enumerate(items):
        if item["start"] is None or item["end"] is None:
            item["start"] = 0.0
            item["end"] = chunk_duration

    # Clamp to the chunk duration.
    result: list[WordTiming] = []
    for idx, item in enumerate(items):
        span: WordSpan = item["span"]
        start = max(0.0, min(float(item["start"]), chunk_duration))
        end = max(start, min(float(item["end"]), chunk_duration))
        result.append(
            WordTiming(
                word=span.word,
                start=round(start, 4),
                end=round(end, 4),
                index=idx,
                original_start=span.start,
                original_end=span.end,
            )
        )
    return result
