"""Retrieve then read, scored end to end against CUAD.

  chunk -> retrieve top-k (BM25) -> read each chunk -> threshold the score
                                                    -> present / absent + span

WHY THE THRESHOLD IS SWEPT RATHER THAN CHOSEN
    The reader always returns a span, so presence is decided by thresholding its
    score. Choosing one threshold by looking at these results would be leakage,
    and a single number would hide the trade: a low threshold finds more clauses
    and invents more, a high one is cautious and misses. The sweep IS the result.

WHAT TO COMPARE AGAINST
    always_absent            accuracy 0.695, recall 0.000   (the floor)
    retrieval recall @5      0.699                          (the ceiling)

    End-to-end recall cannot exceed retrieval recall: a chunk never retrieved
    cannot be read.

Run:
    python -m evals.end_to_end --contracts 5 --k 5
"""

from __future__ import annotations

import argparse
import json
import re

from evals.bm25 import BM25
from evals.chunking import chunk_document
from evals.cuad import Question, Scores, load_questions, overlap
from evals.cuad import Span as GoldSpan
from evals.reader import Reader
from evals.retrieval import question_text

DETAILS_RE = re.compile(r"Details:\s*(.*)$", re.S)


def retrieve(question: Question, chunks: list, bm: BM25, k: int) -> list:
    """Top-k chunks by BM25, always including the document's opening.

    Concise question form here and verbatim in the reader is deliberate and
    measured: the identical boilerplate prefix across all 41 categories dilutes a
    bag of words, while the reader was fine-tuned on the verbatim phrasing.

    WHY CHUNK 0 IS ALWAYS INCLUDED
        BM25 systematically missed the front-loaded categories -- Document Name,
        Agreement Date, Parties, Effective Date. A contract's title is
        "SUPPLY CONTRACT"; the query "Document Name. The name of the contract"
        shares no distinctive term with it, so lexical matching cannot find it.
        But every contract opens with its own identity, which is a structural
        fact rather than a statistical one.

        Reserving one of the k slots for chunk 0, measured on the TRAIN split
        (408 contracts available, 40 sampled, 1,055 answerable questions) so the
        rule is not fitted to the test data it will be scored on:

            k    BM25 alone   + chunk 0    change
            1        0.2796      0.2711    -0.0085
            3        0.4398      0.5981    +0.1583
            5        0.5289      0.7005    +0.1716

        Same reader cost, +17 points at k=5. It costs a little at k=1, where
        spending the only slot on the opening loses when the answer is elsewhere.
    """
    scores = bm.scores(question_text(question, "concise"))
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    if k <= 1 or len(chunks) <= 1:
        return [chunks[i] for i in order[:k]]
    picked = [0, *[i for i in order if i != 0][: k - 1]]
    return [chunks[i] for i in picked]


def run(contracts: int, k: int, thresholds: tuple[float, ...]) -> dict:
    questions = load_questions(limit_contracts=contracts)
    reader = Reader()

    contexts: dict[str, str] = {}
    for q in questions:
        contexts.setdefault(q.contract_id, q.context)

    # predictions[(contract, category)] = list of (score, GoldSpan)
    predictions: dict[tuple[str, str], list[tuple[float, GoldSpan]]] = {}

    for contract_id, text in contexts.items():
        chunks = chunk_document(text)
        bm = BM25([c.text for c in chunks])
        for q in (x for x in questions if x.contract_id == contract_id):
            candidates = retrieve(q, chunks, bm, k)
            answers = reader.read_chunks(q.question, candidates)  # verbatim question
            predictions[(q.contract_id, q.category)] = [
                (a.score, GoldSpan(a.start, a.end, a.text)) for a in answers
            ]

    # Sweep the threshold over the SAME predictions -- no extra model calls.
    sweep = []
    for t in thresholds:
        s = Scores()
        for q in questions:
            preds = [span for score, span in predictions[(q.contract_id, q.category)] if score >= t]
            preds = preds[:1]  # the single best span above the threshold
            if q.has_answer and preds:
                s.true_positive += 1
                s.overlap_sum += overlap(preds, q.gold)
                s.overlap_n += 1
            elif q.has_answer:
                s.false_negative += 1
            elif preds:
                s.false_positive += 1
            else:
                s.true_negative += 1
        sweep.append({"threshold": t, **s.as_dict()})

    return {
        "config": {"contracts": len(contexts), "k": k, "reader": reader.model},
        "questions": len(questions),
        "reader_calls": sum(len(v) for v in predictions.values()),
        "sweep": sweep,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contracts", type=int, default=5)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    thresholds = (0.0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8)
    print(json.dumps(run(args.contracts, args.k, thresholds), indent=2))


if __name__ == "__main__":
    main()
