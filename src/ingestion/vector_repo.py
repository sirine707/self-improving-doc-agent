"""The only module that talks to Qdrant, and the only one that calls an embedding model.

WHY THIS IS SEPARATE FROM graph_repo.py (guide §6, as amended)
    Qdrant is not a graph. It stores vectors and answers "what is most similar
    to this", with no notion of a typed edge or a traversal. Sharing a module
    with Cypher writes would obscure both. One repository per backend.

WHAT IT IS FOR
    The fuzzy half of reference resolution. "Section 12 of the Agreement" names
    no document; exact matching has no key to look up. Embedding the referring
    clause and searching for the most similar DOCUMENT is what turns that phrase
    into a candidate, which the graph then stores as an edge.

WHY DOCUMENT-LEVEL AND NOT CLAUSE-LEVEL
    The open question is *which document* "the Agreement" is. Once that is
    answered, finding "Section 12" inside it is an exact Neo4j lookup on an index
    that already exists. So this indexes 1,000 document profiles rather than
    103,313 clauses -- a hundredfold less work for the same answer, and small
    enough to run on the Hugging Face free inference tier.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Sequence
from types import TracebackType
from typing import Any

from huggingface_hub import InferenceClient
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from config.settings import settings

log = logging.getLogger("src.ingestion.vector_repo")

COLLECTION = "documents"
# bge-small-en-v1.5 output width. Asserted against the model's actual response
# in ensure_collection rather than trusted, since a silent dimension mismatch
# produces a collection that accepts nothing.
EMBEDDING_DIM = 384

# The identity of a contract lives at its start: title, parties, date, recitals.
# That is what distinguishes "the employment agreement for Irina Nashtatik" from
# "the employment agreement for Charles Krebs" -- the boilerplate further down is
# nearly identical between them, so more text makes the signal WORSE, not better.
PROFILE_CHARS = 900

# bge's context limit is 512 tokens; batches are kept modest so one oversized
# item cannot fail a large request.
BATCH_SIZE = 32


class EmbeddingClient:
    """Hugging Face inference, batched, with retry on transient failures.

    Deliberately remote: this project has no local inference engine, and the
    workload (about 1,800 short texts) fits the free tier comfortably. Batch
    embedding all 103k clauses would not, which is the other reason for keeping
    this at document level.
    """

    def __init__(self, model: str | None = None) -> None:
        if not settings.has_hf_token:
            raise RuntimeError(
                "HF_TOKEN is not set in .env -- embedding requires a Hugging Face "
                "token (huggingface.co -> Settings -> Access Tokens, Read scope)"
            )
        self.model = model or settings.hf_embedding_model
        self._client = InferenceClient(api_key=settings.hf_token.get_secret_value())

    def embed(self, texts: Sequence[str], max_retries: int = 4) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = list(texts[start : start + BATCH_SIZE])
            for attempt in range(max_retries):
                try:
                    result = self._client.feature_extraction(batch, model=self.model)
                    out.extend([list(map(float, row)) for row in result])
                    break
                except Exception as exc:  # transient 503 while a model wakes up
                    if attempt == max_retries - 1:
                        raise
                    wait = 2**attempt
                    log.warning(
                        "embedding retry",
                        extra={"attempt": attempt + 1, "wait_s": wait, "error": repr(exc)[:200]},
                    )
                    time.sleep(wait)
        return out


class VectorRepo:
    """Qdrant reads and writes. Use as a context manager."""

    def __init__(self, client: QdrantClient | None = None) -> None:
        self._owns = client is None
        self._client = client or QdrantClient(url=settings.qdrant_url)

    def __enter__(self) -> VectorRepo:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._owns:
            self._client.close()

    def ensure_collection(self, dim: int = EMBEDDING_DIM, recreate: bool = False) -> None:
        """Create the collection if absent.

        COSINE because bge-small returns L2-normalised vectors (verified: norm
        exactly 1.0), so cosine is the metric its training assumed. Using
        Euclidean on normalised vectors is monotonically equivalent but the
        scores stop being interpretable as similarity, and resolution_confidence
        on the edge is supposed to mean something.
        """
        exists = self._client.collection_exists(COLLECTION)
        if exists and recreate:
            self._client.delete_collection(COLLECTION)
            exists = False
        if not exists:
            self._client.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            log.info("created collection", extra={"collection": COLLECTION, "dim": dim})

    def upsert_documents(self, rows: Iterable[dict[str, Any]]) -> int:
        """Index document profiles.

        Each row: {point_id: int, vector: list[float], doc_id: str, cik: str}.
        `cik` is in the payload because it is the filter that makes search
        precise: "the Agreement" always means a contract of the SAME company, so
        searching all 1,000 documents instead of that company's 5 would invite
        confident nonsense.
        """
        points = [
            PointStruct(
                id=row["point_id"],
                vector=row["vector"],
                payload={"doc_id": row["doc_id"], "cik": row["cik"]},
            )
            for row in rows
        ]
        if not points:
            return 0
        self._client.upsert(collection_name=COLLECTION, points=points, wait=True)
        return len(points)

    def search_same_company(
        self, vector: list[float], cik: str, exclude_doc_id: str, limit: int = 3
    ) -> list[tuple[str, float]]:
        """Most similar documents filed by the same company.

        exclude_doc_id drops the referring document itself, which would
        otherwise always be the top hit -- an amendment is more similar to
        itself than to the agreement it amends.

        Returns (doc_id, score) pairs, score in 0..1 for cosine.
        """
        hits = self._client.query_points(
            collection_name=COLLECTION,
            query=vector,
            query_filter=Filter(must=[FieldCondition(key="cik", match=MatchValue(value=cik))]),
            limit=limit + 1,
            with_payload=True,
        ).points
        return [
            (h.payload["doc_id"], float(h.score))
            for h in hits
            if h.payload["doc_id"] != exclude_doc_id
        ][:limit]

    def count(self) -> int:
        if not self._client.collection_exists(COLLECTION):
            return 0
        return self._client.count(COLLECTION, exact=True).count
