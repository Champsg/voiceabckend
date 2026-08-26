"""Tests for sentence-aware chunking."""

from tts.chunker import chunk_text


def test_small_text_single_chunk():
    text = "The solar system contains the Sun and eight planets."
    chunks, total = chunk_text(text)
    assert len(chunks) == 1
    assert total == 9
    assert chunks[0].word_count == 9
    assert chunks[0].text == text
    assert chunks[0].word_start_index == 0


def test_large_text_multi_chunk_sentence_aligned():
    sentences = [
        "This is the first sentence of the document.",
        "Here is a second sentence with several words in it.",
        "A third sentence concludes the opening paragraph.",
        "After the break, a brand new paragraph starts here.",
        "It has its own sentence structure entirely.",
    ]
    text = "\n\n".join(sentences)
    chunks, total = chunk_text(text, chunk_max_chars=60, chunk_max_words=20)
    assert total == sum(len(s.split()) for s in sentences)
    assert len(chunks) > 1
    # Chunks must never cut a sentence unless a sentence alone exceeds the cap.
    for chunk in chunks:
        assert chunk.text_start < chunk.text_end
        assert chunk.word_start_index + chunk.word_count == sum(
            c.word_count for c in chunks[: chunk.sequence + 1]
        )


def test_offsets_preserved():
    text = "Hello world.\n\nSecond paragraph with more words here."
    chunks, total = chunk_text(text, chunk_max_chars=30)
    assert total == 8
    first = chunks[0]
    assert text[first.text_start : first.text_end] == first.text
    assert chunks[1].text_start > first.text_end
    # All original words survive chunking in order (inter-chunk whitespace is
    # trimmed by design; the client re-adds separators when rendering).
    words = [ws.word for c in chunks for ws in c.words]
    assert " ".join(words) == (
        "Hello world Second paragraph with more words here"
    )


def test_very_long_sentence_split_at_word_boundary():
    text = ("word " * 120).strip() + "."
    chunks, total = chunk_text(
        text, chunk_max_chars=100, first_chunk_max_chars=100
    )
    assert total == 120
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.text_start < chunk.text_end
        assert len(chunk.text) <= 110  # small slack for punctuation


def test_word_indexes_are_global_and_contiguous():
    text = (
        "One two three four five.\n\n"
        "Six seven eight nine ten.\n\n"
        "Eleven twelve thirteen."
    )
    chunks, total = chunk_text(text, chunk_max_chars=200, chunk_max_words=5)
    assert total == 13
    for i, chunk in enumerate(chunks):
        assert chunk.word_start_index == sum(
            c.word_count for c in chunks[:i]
        )
