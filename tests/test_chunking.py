"""Tests for document chunking.

Two things here are load-bearing and both were found broken by measurement, not
by reading the code: the overlap must exceed the spans being recovered, and
window-relative offsets must be mapped back to document offsets.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from evals.chunking import (
    OVERLAP_CHARS,
    WINDOW_CHARS,
    Chunk,
    chunk_document,
    find_gold_chunks,
)


def test_short_document_is_one_chunk():
    chunks = chunk_document("a short contract")
    assert len(chunks) == 1
    assert chunks[0].start == 0
    assert chunks[0].text == "a short contract"


def test_empty_document_is_no_chunks():
    assert chunk_document("") == []


def test_chunks_cover_the_whole_document():
    text = " ".join(f"word{i}" for i in range(3000))
    chunks = chunk_document(text)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)
    # No gaps: each chunk starts at or before the previous one's end.
    for a, b in pairwise(chunks):
        assert b.start <= a.end, f"gap between chunk {a.index} and {b.index}"


def test_chunk_text_matches_its_offsets():
    text = " ".join(f"word{i}" for i in range(2000))
    for c in chunk_document(text):
        assert text[c.start : c.end] == c.text


def test_offsets_are_mapped_back_to_the_document():
    """The single most error-prone step in a chunked reader: a model returns
    offsets relative to its window, and CUAD's gold offsets are relative to the
    whole document. Without mapping, every prediction points at the wrong place
    while still looking plausible."""
    c = Chunk(index=3, start=5400, end=7200, text="x" * 1800)
    assert c.to_document_offset(0, 10) == (5400, 5410)
    assert c.to_document_offset(100, 250) == (5500, 5650)


def test_contains_requires_the_whole_span():
    """Partially present is not recoverable, so counting it would overstate
    retrieval recall."""
    c = Chunk(index=0, start=1000, end=2000, text="")
    assert c.contains(1200, 1500) is True
    assert c.contains(1000, 2000) is True
    assert c.contains(900, 1500) is False  # starts before
    assert c.contains(1800, 2100) is False  # ends after


def test_overlap_is_half_the_window():
    """A quarter-window overlap let a 513-character gold span fall into a
    4-character gap between two windows. The constraint is that a span must be
    shorter than the OVERLAP, not the window."""
    assert OVERLAP_CHARS == WINDOW_CHARS // 2


@pytest.mark.parametrize("span_len", [100, 400, 850])
def test_any_span_shorter_than_the_overlap_is_always_recoverable(span_len):
    """Whatever position it starts at, a span shorter than the overlap must
    appear whole in at least one window."""
    text = "x" * 20_000
    chunks = chunk_document(text)
    for start in range(0, 20_000 - span_len, 137):  # a prime, to avoid aligning with the stride
        assert find_gold_chunks(
            chunks, start, start + span_len
        ), f"span [{start}, {start + span_len}) of length {span_len} fits no window"


def test_a_span_longer_than_the_window_fits_nowhere():
    """The architectural ceiling, stated rather than hidden: 4 of CUAD's 2,643
    gold spans exceed 1,800 characters and no 512-token reader can recover them."""
    chunks = chunk_document("x" * 20_000)
    assert find_gold_chunks(chunks, 5000, 5000 + WINDOW_CHARS + 1) == []


def test_boundaries_prefer_whitespace():
    """A window starting mid-word measurably degrades an extractive reader."""
    text = " ".join(f"word{i:04d}" for i in range(1000))
    chunks = chunk_document(text)
    for c in chunks[:-1]:
        assert c.text.endswith(tuple("0123456789")) or c.text[-1] != " "
        # the character after a chunk's end should be a space we broke on
        assert text[c.end : c.end + 1] in (" ", "")
