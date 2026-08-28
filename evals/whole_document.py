"""Read the whole contract at once, with no chunking and no retrieval.

WHY THIS EXISTS
    The chunk-then-retrieve pipeline was built on the assumption that a
    512-token model cannot see a 25,000-character contract. That assumption was
    never tested against the actual endpoint. It is wrong: placing the same
    answer at increasing depth in a synthetic context, the reader found it at
    4,170 characters with score 0.967 -- the Hugging Face inference endpoint does
    its own windowing internally.

    So the whole architecture that chunking and retrieval existed to support may
    be unnecessary. This module is the control arm.

WHAT IT COSTS
    41 calls per contract instead of 41 x k. At k=5 that is a FIFTH of the calls,
    so if it also scores better, chunking and retrieval are pure loss.

Run:
    python -m evals.whole_document --contracts 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time

from huggingface_hub import InferenceClient

from config.settings import settings
from evals.cuad import Scores, Span, load_questions, overlap

log = logging.getLogger("evals.whole_document")
CACHE_DIR = settings.processed_dir / "whole_doc_cache"


class WholeDocReader:
    def __init__(self, model: str | None = None) -> None:
        if not settings.has_hf_token:
            raise RuntimeError("HF_TOKEN is not set in .env")
        self.model = model or settings.hf_classifier_model
        self._client = InferenceClient(api_key=settings.hf_token.get_secret_value())
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def read(self, question: str, context: str, max_retries: int = 6) -> dict | None:
        """Answer `question` from the FULL contract text.

        Retries are tuned for cold starts, not for size. Measured: a 504 Gateway
        Time-out arrives after ~120s while the model loads, and once warm the
        same endpoint served a 175,580-character contract in 15.5s. So the right
        response to a 504 is to wait for the model to warm up, not to shrink the
        input -- an exponential backoff capped at 60s rather than the 8s that let
        a run die after 82 of 205 calls.
        """
        key = f"{self.model}|{question}|{hashlib.sha256(context.encode()).hexdigest()}"
        path = CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"
        if path.exists():
            return json.loads(path.read_text())
        raw = None
        for attempt in range(max_retries):
            try:
                r = self._client.question_answering(
                    question=question, context=context, model=self.model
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
                wait = min(60, 5 * 2**attempt)
                log.warning(
                    "retry",
                    extra={
                        "attempt": attempt + 1,
                        "wait_s": wait,
                        "context_chars": len(context),
                        "error": repr(exc)[:120],
                    },
                )
                time.sleep(wait)
        path.write_text(json.dumps(raw))
        return raw


def run(contracts: int, thresholds: tuple[float, ...]) -> dict:
    questions = load_questions(limit_contracts=contracts)
    reader = WholeDocReader()

    # No chunking, so offsets come back already in document coordinates.
    preds: dict[tuple[str, str], tuple[float, Span] | None] = {}
    for q in questions:
        raw = reader.read(q.question, q.context)
        preds[(q.contract_id, q.category)] = (
            (raw["score"], Span(raw["start"], raw["start"] + len(raw["answer"]), raw["answer"]))
            if raw and raw["answer"]
            else None
        )

    sweep = []
    for t in thresholds:
        s = Scores()
        strict_hits = 0
        for q in questions:
            p = preds[(q.contract_id, q.category)]
            span = [p[1]] if p and p[0] >= t else []
            if q.has_answer and span:
                s.true_positive += 1
                ov = overlap(span, q.gold)
                s.overlap_sum += ov
                s.overlap_n += 1
                if ov > 0.5:
                    strict_hits += 1
            elif q.has_answer:
                s.false_negative += 1
            elif span:
                s.false_positive += 1
            else:
                s.true_negative += 1
        d = s.as_dict()
        d["threshold"] = t
        # The strict bar the funnel used: right category AND mostly the right words.
        d["spans_over_half_overlap"] = strict_hits
        d["strict_recall"] = round(strict_hits / (s.true_positive + s.false_negative), 4)
        sweep.append(d)

    return {
        "config": {"contracts": contracts, "reader": reader.model, "chunking": "none"},
        "questions": len(questions),
        "reader_calls": len(preds),
        "sweep": sweep,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contracts", type=int, default=5)
    args = ap.parse_args()
    print(json.dumps(run(args.contracts, (0.0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6)), indent=2))


if __name__ == "__main__":
    main()
