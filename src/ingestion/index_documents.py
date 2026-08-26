"""Embed one profile per document and index it in Qdrant.

The profile is the document's OPENING text, not the whole thing. A contract's
identity -- title, parties, date, recitals -- lives in its first paragraphs. The
boilerplate further down is near-identical between two employment agreements for
different executives, so including it actively dilutes the signal that tells them
apart, which is exactly the distinction fuzzy resolution has to make.

Run:
    python -m src.ingestion.index_documents            # all
    python -m src.ingestion.index_documents --limit 20 # a sample first
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.config
from pathlib import Path

import yaml

from config.settings import settings
from src.ingestion.vector_repo import PROFILE_CHARS, EmbeddingClient, VectorRepo

log = logging.getLogger("src.ingestion.index_documents")


def setup_logging() -> None:
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "logging.yaml"
    logging.config.dictConfig(yaml.safe_load(cfg_path.read_text()))


def profile_text(payload: dict) -> str:
    """What gets embedded for one document.

    The MCC metadata fields are prepended deliberately: `company_name` and
    `parties` are the strongest identity signal available, and they are exactly
    what "the Agreement" implicitly refers to. Relying on the contract body alone
    would throw that away.
    """
    meta = payload.get("source_metadata", {})
    header = " | ".join(
        str(meta.get(k, "")) for k in ("company_name", "label", "date_filed", "parties")
    )
    return f"{header}\n{payload['canonical_text'][:PROFILE_CHARS]}"


def cik_of(doc_id: str) -> str:
    """doc_id is cik_accession_filename, so the CIK is the first field."""
    return doc_id.split("_", 1)[0]


def run(src: Path, limit: int | None, recreate: bool) -> dict:
    files = sorted(src.glob("*.json"))
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"no JSON in {src} — run extract_html.py first")

    embedder = EmbeddingClient()
    with VectorRepo() as vectors:
        vectors.ensure_collection(recreate=recreate)

        written = 0
        # Batched by file group so a failure costs one batch, not the whole run.
        for start in range(0, len(files), 32):
            chunk = files[start : start + 32]
            payloads = [json.loads(f.read_text()) for f in chunk]
            texts = [profile_text(p) for p in payloads]
            vecs = embedder.embed(texts)

            rows = [
                {
                    # Qdrant needs an integer or UUID id; the doc_id is a string,
                    # so a stable hash of it keeps upserts idempotent across runs.
                    "point_id": abs(hash(p["document"]["doc_id"])) % (2**63),
                    "vector": v,
                    "doc_id": p["document"]["doc_id"],
                    "cik": cik_of(p["document"]["doc_id"]),
                }
                for p, v in zip(payloads, vecs, strict=True)
            ]
            written += vectors.upsert_documents(rows)
            log.info("indexed", extra={"batch": start // 32, "documents": len(rows)})

        return {"files": len(files), "indexed": written, "collection_size": vectors.count()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=settings.processed_dir / "contracts")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    args = ap.parse_args()

    setup_logging()
    print(json.dumps(run(args.src, args.limit, args.recreate), indent=2))


if __name__ == "__main__":
    main()
