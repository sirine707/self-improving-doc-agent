"""Load extracted JSON into Neo4j.

SEPARATE FROM EXTRACTION ON PURPOSE
    extract_html.py writes JSON; this reads it. Two benefits: a parsing bug does
    not mean re-loading the database, and a loading bug does not mean re-parsing
    28,817 files. Each side can be re-run alone.

Run:
    python -m src.ingestion.load_to_graph
    python -m src.ingestion.load_to_graph --wipe   # clear graph first
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.config
from pathlib import Path

import yaml

from config.settings import settings
from src.ingestion.graph_repo import GraphRepo
from src.schemas import Clause, Document

log = logging.getLogger("src.ingestion.load_to_graph")


def setup_logging() -> None:
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "logging.yaml"
    logging.config.dictConfig(yaml.safe_load(cfg_path.read_text()))


def load_file(repo: GraphRepo, path: Path) -> int:
    payload = json.loads(path.read_text())
    # Re-validating on the way in, rather than trusting the JSON on disk. The
    # file could have been written by an older extractor version, or edited.
    document = Document(**payload["document"])
    clauses = [Clause(**c) for c in payload["clauses"]]

    repo.save_document(document)
    return repo.save_clauses(clauses)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=settings.processed_dir / "contracts")
    ap.add_argument("--wipe", action="store_true", help="delete all nodes before loading")
    args = ap.parse_args()

    setup_logging()
    files = sorted(args.src.glob("*.json"))
    if not files:
        raise SystemExit(f"no JSON found in {args.src} — run extract_html.py first")

    with GraphRepo() as repo:
        if args.wipe:
            repo._run("MATCH (n) DETACH DELETE n")
            log.warning("graph wiped before load")

        total = 0
        for path in files:
            n = load_file(repo, path)
            total += n
            log.info("loaded", extra={"file": path.name, "clauses": n})

        print(
            json.dumps(
                {"files": len(files), "clauses_written": total, "graph": repo.counts()}, indent=2
            )
        )


if __name__ == "__main__":
    main()
