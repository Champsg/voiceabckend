"""Text helpers: validation, word tokenization, normalization."""

from __future__ import annotations

import re

# Words are contiguous runs of letters, digits and apostrophes. This matches
# how both the backend chunker and the Flutter client split displayed text, so
# global word indexes stay in sync between the two.
WORD_RE = re.compile(r"[A-Za-z0-9']+", re.UNICODE)

# Rough detection of non-English scripts. Excludes fullwidth ASCII / punctuation forms
# (\uFF00-\uFF5E, etc.) so fullwidth commas, quotes, brackets, and symbols are not
# flagged as non-English scripts.
_NON_LATIN_RE = re.compile(
    r"[\u0400-\u04FF\u0530-\u058F\u0590-\u05FF\u0600-\u06FF"
    r"\u0900-\u097F\u0A00-\u0A7F\u0B00-\u0B7F\u0C00-\u0C7F\u0D00-\u0D7F"
    r"\u0E00-\u0E7F\u0E80-\u0EFF\u10A0-\u10FF\u1100-\u11FF"
    r"\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF"
    r"\uF900-\uFAFF\uFF65-\uFF9F\uFFA0-\uFFBE]"
)


def validate_english(text: str, strict: bool = True) -> str | None:
    """Return an error message if the text looks non-English, else None."""
    if not text.strip():
        return "Text must not be empty."
    if strict:
        sample = text[:20_000]
        latin_chars = len(re.findall(r"[A-Za-z]", sample))
        non_latin = _NON_LATIN_RE.findall(sample)
        non_latin_chars = len(non_latin)

        # If there are no Latin characters and there are non-Latin characters, reject:
        if non_latin_chars > 0 and latin_chars == 0:
            return (
                "This application supports English text only. "
                "Please paste English text and try again."
            )

        # Tolerates stray non-Latin characters (e.g. author notes, translated web novel names),
        # but rejects if a significant portion (> 20% of letters) is non-Latin script.
        total_letters = latin_chars + non_latin_chars
        if total_letters > 0 and (non_latin_chars / total_letters) > 0.20:
            return (
                "This application supports English text only. "
                "Please paste English text and try again."
            )
    return None


def word_spans(text: str, start_offset: int = 0) -> list[tuple[int, int, str]]:
    """Return (start, end, word) spans for ``text``.

    Offsets are relative to ``text`` unless ``start_offset`` is provided, in
    which case they are absolute within the containing document.
    """
    return [
        (m.start() + start_offset, m.end() + start_offset, m.group(0))
        for m in WORD_RE.finditer(text)
    ]


def count_words(text: str) -> int:
    return sum(1 for _ in WORD_RE.finditer(text))


def normalize_word(word: str) -> str:
    """Lowercase and strip punctuation for fuzzy matching."""
    return re.sub(r"[^a-z0-9]+", "", word.lower())


def is_numeric_word(word: str) -> bool:
    return bool(re.search(r"\d", word))


# Common abbreviations misaki/Kokoro expands into full words. Used to improve
# spoken-token -> original-text alignment.
WORD_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "mr": ("mister",),
    "mrs": ("misses", "mrs"),
    "ms": ("miss",),
    "dr": ("doctor",),
    "st": ("saint", "street"),
    "jr": ("junior",),
    "sr": ("senior",),
    "vs": ("versus",),
    "etc": ("et", "cetera"),
    "e.g": ("eg",),
    "i.e": ("ie",),
    "&": ("and",),
}


def candidate_forms(word: str) -> list[str]:
    """Return normalized forms a spoken token might take for ``word``."""
    norm = normalize_word(word)
    forms = [norm]
    expanded = WORD_EXPANSIONS.get(norm)
    if expanded:
        forms.extend(normalize_word(part) for part in expanded)
    return list(dict.fromkeys(f for f in forms if f))
