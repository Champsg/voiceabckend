"""Tests for spoken-token -> original-text alignment."""

from tts.alignment import SpokenToken, align_timings
from tts.chunker import WordSpan


def _words(*items: tuple[str, int, int]) -> list[WordSpan]:
    return [WordSpan(word, start, end) for word, start, end in items]


def _tokens(*items: tuple[str, float, float]) -> list[SpokenToken]:
    return [SpokenToken(word, start, end) for word, start, end in items]


def test_exact_match_alignment():
    originals = _words(
        ("The", 0, 3),
        ("solar", 4, 9),
        ("system", 10, 16),
        ("contains", 17, 25),
        ("the", 26, 29),
        ("Sun", 30, 33),
    )
    spoken = _tokens(
        ("The", 0.0, 0.19),
        ("solar", 0.2, 0.58),
        ("system", 0.59, 1.02),
        ("contains", 1.03, 1.47),
        ("the", 1.48, 1.52),
        ("Sun", 1.53, 1.9),
    )
    timings = align_timings(originals, spoken, 1.95)
    assert [t.word for t in timings] == [
        "The",
        "solar",
        "system",
        "contains",
        "the",
        "Sun",
    ]
    assert timings[1].start == 0.2
    assert timings[1].end == 0.58
    assert timings[1].original_start == 4
    assert timings[1].original_end == 9
    assert timings[1].index == 1


def test_expansion_alignment():
    originals = _words(("Dr.", 0, 3), ("Smith", 4, 9))
    spoken = _tokens(("Doctor", 0.0, 0.6), ("Smith", 0.7, 1.4))
    timings = align_timings(originals, spoken, 1.5)
    assert timings[0].word == "Dr."
    assert timings[0].start == 0.0
    assert timings[0].end == 0.6
    assert timings[1].word == "Smith"


def test_number_expansion_merged_into_one_word():
    originals = _words(("There", 0, 5), ("were", 6, 10), ("123", 11, 14), ("cats", 15, 19))
    spoken = _tokens(
        ("There", 0.0, 0.3),
        ("were", 0.31, 0.6),
        ("one", 0.61, 0.8),
        ("hundred", 0.81, 1.0),
        ("twenty", 1.01, 1.2),
        ("three", 1.21, 1.4),
        ("cats", 1.41, 1.7),
    )
    timings = align_timings(originals, spoken, 1.8)
    assert timings[2].word == "123"
    assert timings[2].start == 0.61
    assert timings[2].end == 1.4
    assert timings[3].word == "cats"
    assert timings[3].start == 1.41


def test_missing_token_filled_between_anchors():
    originals = _words(("Hello", 0, 5), ("xyzzy", 6, 11), ("world", 12, 17))
    spoken = _tokens(("Hello", 0.0, 0.4), ("world", 0.8, 1.2))
    timings = align_timings(originals, spoken, 1.3)
    assert timings[1].word == "xyzzy"
    assert timings[1].start >= 0.4
    assert timings[1].end <= 0.8
    assert timings[1].start < timings[1].end


def test_no_spoken_tokens_proportional_fallback():
    originals = _words(("Alpha", 0, 5), ("Beta", 6, 10))
    timings = align_timings(originals, [], 2.0)
    assert timings[0].start == 0.0
    assert timings[1].end == 2.0
    assert timings[0].end <= timings[1].start
