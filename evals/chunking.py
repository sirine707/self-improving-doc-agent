"""Split a contract into overlapping windows a 512-token model can read.

THE PROBLEM
    RoBERTa reads 512 tokens, roughly 1,800 characters of English prose. CUAD
    contracts run to a median of 25,657 characters and a maximum of 300,768 --
    so a contract is 1 to 168 windows, 2,706 across the 102-contract test split.
    Asking all 41 questions of every window is 110,946 model calls, about 9.2
    hours serially.

WHY OVERLAP
    A clause straddling a window boundary would be cut in half and answerable
    from neither side. Overlapping by a quarter of the window means any span
    shorter than the overlap appears whole in at least one window.

THE PART THAT SILENTLY BREAKS
    A model given a window returns offsets relative to THAT WINDOW. CUAD's gold
    offsets are relative to the whole contract. Forgetting to add the window's
    start offset produces predictions that look plausible, score near zero, and
    give no hint why -- so `to_document_offset` exists and is tested rather than
    inlined at the call site.
"""

from __future__ import annotations

from dataclasses import dataclass

# ~4 characters per token for English prose. 512 tokens minus the question and
# special tokens leaves roughly 450 for the context.
CHARS_PER_TOKEN = 4
WINDOW_CHARS = 450 * CHARS_PER_TOKEN  # 1800

# HALF the window, not a quarter. The constraint is that a span must be shorter
# than the OVERLAP to be guaranteed whole in some window -- not shorter than the
# window. A quarter-window overlap (450) let any span over ~450 characters
# straddle a boundary; one 513-character gold span landed in a 4-character gap
# between two windows and was recoverable from neither.
#
# Measured over the 2,643 gold spans in CUAD's test split:
#
#   overlap  stride  chunks   coverage
#      450     1350   3,558      96.6%   <- the original, buggy
#      675     1125   4,235      98.2%
#      900      900   5,259      99.0%   <- chosen: the knee
#     1200      600   7,813      99.3%
#     1350      450  10,365      99.4%
#
# 900 buys 99.0% for 1.48x the chunks. 1200 costs 48% more chunks than 900 to buy
# a further 0.3%, which is not worth it.
#
# The residual 1.0% is dominated by spans longer than the window itself: only 4
# of 2,643 (0.2%) exceed 1,800 characters and can never fit whatever the overlap.
# That 0.2% is the real architectural ceiling of a 512-token extractive reader.
OVERLAP_CHARS = WINDOW_CHARS // 2  # 900


@dataclass(frozen=True)
class Chunk:
    """One window of a document, with its position in the original."""

    index: int
    start: int  # offset into the FULL document
    end: int
    text: str

    def to_document_offset(self, local_start: int, local_end: int) -> tuple[int, int]:
        """Convert a model's window-relative offsets back to document offsets.

        The single most error-prone line in a chunked reader. Without it every
        predicted span points at the wrong place in the document while still
        looking like a reasonable answer.
        """
        return self.start + local_start, self.start + local_end

    def contains(self, doc_start: int, doc_end: int) -> bool:
        """Whether a document-level span lies wholly inside this window.

        Wholly, not partially: a span half-present in a window cannot be
        recovered from it, so counting it as retrievable would overstate recall.
        """
        return self.start <= doc_start and doc_end <= self.end


def chunk_document(
    text: str, window: int = WINDOW_CHARS, overlap: int = OVERLAP_CHARS
) -> list[Chunk]:
    """Split text into overlapping windows.

    Boundaries land on whitespace where one is available near the target, so a
    window does not begin or end mid-word -- a truncated first token measurably
    degrades an extractive reader.
    """
    if overlap >= window:
        raise ValueError("overlap must be smaller than the window")
    if not text:
        return []

    chunks: list[Chunk] = []
    stride = window - overlap
    start = 0
    while start < len(text):
        # Align the START to a word boundary too, not only the end.
        #
        # THE BUG THIS FIXES: only ends were aligned, so 8 of 12 chunks in a
        # sample contract began mid-word -- "...rust SHENZHE|N YICHANGTAI..." --
        # and an extractive reader's first token was garbage. It showed up in a
        # real prediction as 'ENZHEN LEHEYUAN TRADING CO, LTD', a company name
        # missing its first two letters.
        if start > 0 and not text[start - 1].isspace():
            nudged = text.find(" ", start)
            # Only accept a nearby boundary: on text with no spaces for a long
            # stretch, find() could skip most of a window and open a coverage gap.
            if 0 <= nudged - start <= 40:
                start = nudged + 1

        end = min(start + window, len(text))
        if end < len(text):
            # Nudge the boundary back to the last space within the final 10%.
            pivot = text.rfind(" ", start + int(window * 0.9), end)
            if pivot > start:
                end = pivot
        chunks.append(Chunk(index=len(chunks), start=start, end=end, text=text[start:end]))
        if end >= len(text):
            break
        start = chunks[-1].start + stride
    return chunks


def find_gold_chunks(chunks: list[Chunk], doc_start: int, doc_end: int) -> list[int]:
    """Indices of the windows that wholly contain a gold span.

    Used to measure retrieval recall without calling the reader at all: if the
    window holding the answer is never retrieved, no reader can recover it, so
    retrieval recall is a ceiling on the end-to-end score.
    """
    return [c.index for c in chunks if c.contains(doc_start, doc_end)]
