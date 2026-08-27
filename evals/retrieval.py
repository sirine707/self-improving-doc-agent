"""Measure whether retrieval can find the chunk holding the answer.

WHY MEASURE THIS BEFORE BUILDING THE READER
    Asking all 41 CUAD questions of all 5,259 chunks is 215,619 model calls.
    Retrieval cuts that to a handful of chunks per question -- but only if it
    actually finds the right one. Retrieval recall is a hard CEILING on the
    end-to-end score:

        retrieval recall @ k   x   reader accuracy   =   end-to-end

    If recall@5 is 0.60, no reader can beat 0.60. That is worth knowing for the
    price of ~166 embedding calls rather than 215,619 reader calls.

WHY EXACT COSINE IN MEMORY RATHER THAN QDRANT
    5,259 vectors of 384 floats is 8MB -- a matrix multiply. Qdrant's HNSW index
    is APPROXIMATE, so measuring through it would blend retrieval quality with
    index approximation error. In memory gives the ceiling of what retrieval can
    do; Qdrant is for production, where 3.48M vectors will not fit in a matrix.

Run:
    python -m evals.retrieval --contracts 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from config.settings import settings
from evals.bm25 import BM25
from evals.chunking import chunk_document, find_gold_chunks
from evals.cuad import Question, load_questions
from src.ingestion.vector_repo import EmbeddingClient

CACHE_DIR = settings.processed_dir / "eval_cache"

# CUAD wraps every question in identical boilerplate: "Highlight the parts (if
# any) of this contract related to "X" that should be reviewed by a lawyer.
# Details: ...". The prefix is the same for all 41 categories, so it contributes
# nothing that distinguishes them -- it may actively dilute the embedding.
DETAILS_RE = re.compile(r"Details:\s*(.*)$", re.S)


def question_text(q: Question, form: str) -> str:
    """The text embedded to represent a question.

    Two forms compared because it is cheap to and the answer is not obvious:
      full     -- CUAD's question verbatim, boilerplate included
      concise  -- the category name plus its Details sentence, prefix stripped
    """
    if form == "full":
        return q.question
    m = DETAILS_RE.search(q.question)
    details = m.group(1).strip() if m else ""
    return f"{q.category}. {details}"


# Reciprocal Rank Fusion. score(doc) = sum over rankers of 1 / (RRF_K + rank).
#
# Chosen over normalising and adding the raw scores because cosine lives in
# [-1, 1] while BM25 is unbounded and its scale shifts with the corpus -- any
# weighted sum of the two needs calibration that would itself have to be tuned,
# and tuning it on the test split is leakage. RRF uses only RANKS, so it needs no
# calibration at all.
#
# RRF_K=60 is the value from the original Cormack et al. paper, left untuned for
# the same reason. It damps the influence of top ranks: 1/61 vs 1/62 for ranks 1
# and 2 means a ranker must be consistently right, not occasionally emphatic.
RRF_K = 60


def rrf_fuse(*rankings: list[int]) -> list[int]:
    """Fuse several ranked lists of chunk indices into one."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores, key=lambda i: -scores[i])


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.npy"


def embed_cached(texts: list[str], embedder: EmbeddingClient, label: str) -> np.ndarray:
    """Embed with an on-disk cache, so iterating on retrieval logic is free.

    Keyed by the content of the texts, not by `label`: a changed chunking
    strategy produces different text and must not silently reuse old vectors.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = label + "|" + hashlib.sha256("\x00".join(texts).encode()).hexdigest()
    path = _cache_path(key)
    if path.exists():
        return np.load(path)
    vectors = np.asarray(embedder.embed(texts), dtype=np.float32)
    np.save(path, vectors)
    return vectors


def measure(contracts: int, form: str, ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict:
    """Retrieval recall for three arms: dense, BM25, and their RRF fusion.

    All three are measured on the same questions in the same run, so the
    comparison is not confounded by a differing sample.
    """
    questions = load_questions(limit_contracts=contracts)
    embedder = EmbeddingClient()

    # The 41 questions are identical across every contract, so they embed ONCE.
    categories: dict[str, str] = {}
    for q in questions:
        categories.setdefault(q.category, question_text(q, form))
    cat_names = sorted(categories)
    q_vecs = embed_cached([categories[c] for c in cat_names], embedder, f"questions-{form}")
    q_index = {c: i for i, c in enumerate(cat_names)}

    contexts: dict[str, str] = {}
    for q in questions:
        contexts.setdefault(q.contract_id, q.context)

    arms = ("dense", "bm25", "hybrid")
    hits = {arm: dict.fromkeys(ks, 0) for arm in arms}
    scored = unreachable = 0

    for contract_id, text in contexts.items():
        chunks = chunk_document(text)
        c_vecs = embed_cached([c.text for c in chunks], embedder, f"chunks-{contract_id}")
        bm = BM25([c.text for c in chunks])

        # Both sides are L2-normalised by bge, so a dot product IS cosine.
        #
        # errstate suppresses SPURIOUS warnings, verified as such: numpy 2.2 on
        # Apple's Accelerate BLAS raises "divide by zero", "overflow" and
        # "invalid value" on float32 matmul even when the result is exact.
        # Checked against float64 -- max absolute difference 7.4e-07, all values
        # inside [-1, 1]. Suppressed narrowly so it cannot mask a real problem.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            sims = c_vecs @ q_vecs.T  # (n_chunks, n_questions)

        for q in (x for x in questions if x.contract_id == contract_id and x.has_answer):
            gold_idx = {i for g in q.gold for i in find_gold_chunks(chunks, g.start, g.end)}
            if not gold_idx:
                unreachable += 1
                continue
            scored += 1

            dense_rank = np.argsort(-sims[:, q_index[q.category]]).tolist()
            bm_scores = bm.scores(categories[q.category])
            bm_rank = sorted(range(len(chunks)), key=lambda i: -bm_scores[i])
            fused = rrf_fuse(dense_rank, bm_rank)

            for arm, ranking in (("dense", dense_rank), ("bm25", bm_rank), ("hybrid", fused)):
                for k in ks:
                    if gold_idx & set(ranking[:k]):
                        hits[arm][k] += 1

    return {
        "question_form": form,
        "contracts": len(contexts),
        "questions_scored": scored,
        "skipped_span_fits_no_window": unreachable,
        "recall": {
            arm: {f"@{k}": round(hits[arm][k] / scored, 4) if scored else 0.0 for k in ks}
            for arm in arms
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contracts", type=int, default=20)
    ap.add_argument("--form", choices=("full", "concise", "both"), default="both")
    args = ap.parse_args()

    forms = ("full", "concise") if args.form == "both" else (args.form,)
    for form in forms:
        print(json.dumps(measure(args.contracts, form), indent=2))


if __name__ == "__main__":
    main()
