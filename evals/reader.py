"""The reader: extract an answer span from one chunk, given one question.

WHERE THIS SITS
    retriever  ->  "the answer is probably in chunks 7, 12, 3, 19, 41"
    reader     ->  for each: "in this chunk, the answer is characters 340-512"

THE MODEL ALWAYS ANSWERS, SO THE SCORE IS THE DECISION
    An extractive QA model returns its best span whatever it is asked -- there is
    no "nothing here" output. Verified on a two-sentence contract:

        Non-Compete (present)  ->  score 0.9692, correct span
        Insurance   (absent)   ->  score 0.0000, same wrong span

    So presence is decided by thresholding the score, not by the model. The
    threshold is therefore the most important parameter in this pipeline, and
    picking it by looking at test-split results would be leakage -- hence the
    reader returns raw scores and the eval sweeps the threshold into a curve.

WHY CUAD'S VERBATIM QUESTION FORMAT HERE, WHEN RETRIEVAL PREFERRED A CONCISE ONE
    The model was fine-tuned on CUAD's exact phrasing, and it shows: verbatim
    separated present from absent as 0.9692 vs 0.0000, the concise form as 0.9464
    vs 0.0006, and on one category the concise form scored 0.1436 on a wrong span
    where verbatim scored 0.0006. Retrieval measured the opposite way round
    because embedding an identical boilerplate prefix across all 41 categories
    dilutes it. Two components, two different best inputs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import InferenceClient

from config.settings import settings
from evals.chunking import Chunk

log = logging.getLogger("evals.reader")

CACHE_DIR = settings.processed_dir / "reader_cache"

# CUAD's exact question template, reconstructed so a question can be built for
# any category rather than only replayed from the dataset.
CUAD_TEMPLATE = (
    'Highlight the parts (if any) of this contract related to "{category}" that '
    "should be reviewed by a lawyer. Details: {details}"
)


@dataclass(frozen=True)
class Answer:
    """One extracted span, already mapped to DOCUMENT offsets."""

    start: int
    end: int
    text: str
    score: float
    chunk_index: int


class Reader:
    """Extractive QA over chunks, with an on-disk cache.

    Cached because a reader call is the expensive unit in this project: one per
    (question, chunk) pair, so sweeping a threshold or fixing an aggregation bug
    must not mean paying for the whole run again.
    """

    def __init__(self, model: str | None = None) -> None:
        if not settings.has_hf_token:
            raise RuntimeError("HF_TOKEN is not set in .env")
        self.model = model or settings.hf_classifier_model
        self._client = InferenceClient(api_key=settings.hf_token.get_secret_value())
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, question: str, chunk_text: str) -> Path:
        key = f"{self.model}|{question}|{chunk_text}"
        return CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"

    def read_chunk(self, question: str, chunk: Chunk, max_retries: int = 4) -> Answer | None:
        """Best span for `question` within `chunk`, in document offsets.

        Returns None only on a genuinely empty answer -- a low score is still an
        answer, because the caller decides presence by thresholding.
        """
        path = self._cache_path(question, chunk.text)
        if path.exists():
            raw = json.loads(path.read_text())
        else:
            raw = None
            for attempt in range(max_retries):
                try:
                    r = self._client.question_answering(
                        question=question, context=chunk.text, model=self.model
                    )
                    raw = {
                        "answer": r.answer,
                        "score": float(r.score),
                        "start": int(r.start),
                        "end": int(r.end),
                    }
                    break
                except Exception as exc:
                    if attempt == max_retries - 1:
                        raise
                    wait = 2**attempt
                    log.warning(
                        "reader retry",
                        extra={"attempt": attempt + 1, "wait_s": wait, "error": repr(exc)[:160]},
                    )
                    time.sleep(wait)
            path.write_text(json.dumps(raw))

        if not raw or not raw["answer"]:
            return None
        # The model's offsets are relative to the CHUNK. Mapping them back is the
        # step that silently produces plausible predictions scoring zero.
        doc_start, doc_end = chunk.to_document_offset(raw["start"], raw["end"])
        return Answer(
            start=doc_start,
            end=doc_end,
            text=raw["answer"],
            score=raw["score"],
            chunk_index=chunk.index,
        )

    def read_chunks(self, question: str, chunks: list[Chunk]) -> list[Answer]:
        """Read every candidate chunk, best-scoring first.

        All answers are returned rather than just the top one: the eval needs the
        full score distribution to sweep a presence threshold, and keeping the
        runners-up makes it possible to ask later whether taking the top two
        chunks' answers beats taking one.
        """
        answers = [a for c in chunks if (a := self.read_chunk(question, c)) is not None]
        return sorted(answers, key=lambda a: -a.score)
