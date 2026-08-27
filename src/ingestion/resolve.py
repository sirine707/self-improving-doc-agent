"""Reference resolution: turn phrases like "Section 12" into edges in the graph.

TWO HALVES (guide §6), and this module implements the FIRST one.

  EXACT (here)   "notwithstanding anything in this Section 13"
                 -> the target is a section of THIS document. Look it up by
                    number in Neo4j. Deterministic, free, confidence 1.0.

  FUZZY (later)  "Section 12 of the Agreement is hereby amended"
                 -> "the Agreement" names no document. Which of the company's
                    filings is it? That needs embeddings and Qdrant, and it
                    produces edges with confidence < 1.0.

Doing the exact half first answers a question worth knowing before spending
anything on models: how many references resolve with no model at all? Whatever
is left is the fuzzy half's actual workload.

Run:
    python -m src.ingestion.resolve --limit 50 --dry-run
    python -m src.ingestion.resolve
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.config
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from config.settings import settings
from src.ingestion.graph_repo import GraphRepo
from src.schemas import Clause, ReferenceEdge, ReferenceType, ResolutionMethod

RESOLVER_VERSION = "resolve_exact@0.4.0"  # 0.4.0: read from disk, batch writes

log = logging.getLogger("src.ingestion.resolve")


# --- detecting references ---------------------------------------------------

# "Section 12", "Section 5(e)", "Article IV", "Clause 2.1", "Section 409A".
# The number token is captured separately because that is the join key: heading
# text varies ("12 Notices", "SECTION 12", "Section 12 (NOTICE)") but the number
# is stable.
REFERENCE_RE = re.compile(
    r"\b(?P<kind>Section|Article|Clause)\s+"
    r"(?P<number>\d+(?:\.\d+)*[A-Z]?|[IVXLC]+)\b"
    r"(?:\s*\((?P<sub>[a-zA-Z0-9]{1,4})\))?",
)

# "this Section 13" / "this Agreement" -- an explicit marker that the target is
# inside the current document.
THIS_SCOPE_RE = re.compile(r"\bthis\s+(?:Section|Article|Clause)\s+", re.I)

# "of the Agreement", "of the Existing Agreement", "under the Employment
# Agreement" -- points OUT of this document, to one it does not name.
OTHER_DOC_RE = re.compile(
    r"\b(?:of|under|in)\s+(?:the|that|such)\s+(?:[A-Z][A-Za-z]*\s+){0,3}Agreement\b",
)

# Language that makes a reference a REPLACEMENT rather than a mention.
SUPERSEDE_RE = re.compile(
    r"deleted in its entirety and replaced|amended and restated|" r"is hereby (?:deleted|replaced)",
    re.I,
)
AMEND_RE = re.compile(r"is hereby amended|hereby amend|amendment to", re.I)


@dataclass(frozen=True)
class Mention:
    """One reference found in a clause's text."""

    raw: str
    number: str  # the join key, e.g. "12", "2.1", "IV"
    subsection: str | None  # "(e)" -> "e"
    intra_document: bool  # True when the target is in this same document
    window: str  # surrounding text, used to type the edge


def classify_reference_type(window: str) -> ReferenceType:
    """What KIND of edge this reference implies, judged from a WINDOW around the
    mention rather than the whole clause.

    Reading the whole clause was a real bug: a title page reading "Amended and
    Restated Fiscal 2002 Share Incentive Plan" made every reference in it a
    'supersedes' edge -- "Amended and Restated" there is part of the plan's NAME.
    A long clause with one amendment sentence likewise re-typed all its unrelated
    citations. Type is a property of the mention, not the paragraph.

    Distinguishing these is the whole point of the graph: "supersedes" means the
    target is no longer in force, which similarity search can never tell you.
    """
    if SUPERSEDE_RE.search(window):
        return ReferenceType.supersedes
    if AMEND_RE.search(window):
        return ReferenceType.amends
    return ReferenceType.cites


def find_mentions(text: str) -> list[Mention]:
    """Every section reference in one clause, tagged with its likely scope.

    Scope is decided from the words AROUND the reference, not the number:
    "this Section 13" stays inside the document, "Section 12 of the Agreement"
    leaves it. A bare "Section 12" is treated as intra-document, which is the
    common case in a self-contained contract.
    """
    mentions = []
    for m in REFERENCE_RE.finditer(text):
        # Look at a window around the match rather than the whole clause: a long
        # clause may contain several references with different scopes.
        window = text[max(0, m.start() - 40) : m.end() + 60]
        intra = bool(THIS_SCOPE_RE.search(window)) or not OTHER_DOC_RE.search(window)
        mentions.append(
            Mention(
                raw=m.group(0),
                number=m.group("number").upper(),
                subsection=m.group("sub"),
                intra_document=intra,
                window=window,
            )
        )
    return mentions


# --- matching a reference to a clause ---------------------------------------

# A clause that OPENS a section starts with its number: "2. Salary .",
# "Section 12 (NOTICE) .", "ARTICLE IV -".
#
# Deliberately reads the clause TEXT rather than the section_heading field.
# section_heading is tuned for precision -- it deliberately returns None rather
# than risk a wrong value -- and measuring resolution showed the cost of that:
# 83% of references (1,251 of 1,501) failed with target_heading_never_detected,
# because headings written as `Section 2 ("TERM") .` are not captured (the title
# is in quotes, and the heading regex expects a bare capital letter).
#
# Coupling resolution to that field made a cosmetic-precision decision silently
# cap resolution recall. Reading the text directly decouples them, and needs no
# re-extraction: it works on the clauses already in the graph.
#
# The follower group is what prevents false positives: "1650 Farnam Street"
# (a street number) and "100% of base salary" must not look like sections.
# What actually opens a section, in two strong forms. Precision matters more
# than recall here: a wrong index entry produces a confidently wrong edge.
#
# Measured on the first pass, 98% of edge targets began with a bare number,
# because a loose pattern indexed LIST ITEMS as sections -- "33. objectives at
# targeted levels during the balance of a Performance Period" is item 33 of a
# list, not Section 33. Those produced edges pointing at the wrong text.
#
# Form A: an explicit keyword. "Section 12 (NOTICE)", "ARTICLE IV".
KEYWORD_OPENER_RE = re.compile(
    r"^\s*(?:SECTION|ARTICLE|CLAUSE)\s+" r"(\d{1,3}(?:\.\d{1,3})*[A-Z]?|[IVXLC]{1,6})\b",
    re.I,
)

# Form B: a numbered heading whose title is CAPITALISED and terminated.
# "2. Salary ." yes; "33. objectives at targeted levels" no, because a real
# heading's title starts with a capital and a list item's continuation does not.
NUMBERED_HEADING_RE = re.compile(
    r"^\s*(\d{1,3}(?:\.\d{1,3})*[A-Z]?)\s*[.)]\s+"
    r"[\"\u201c(]?[A-Z][A-Za-z\u2019' \-,&]{2,60}?\s*(?:[.:\u2014]|$)",
)


def section_index(clauses: list[Clause]) -> dict[str, str]:
    """number -> node_id of the clause that OPENS that section, per document.

    setdefault, not assignment: the FIRST clause opening a section is the one a
    citation should land on. Later clauses in the same section are its body.
    """
    index: dict[str, str] = {}
    # Keyword openers are the stronger signal, so they are indexed first and a
    # numbered-heading match cannot displace one (setdefault).
    for pattern in (KEYWORD_OPENER_RE, NUMBERED_HEADING_RE):
        for clause in clauses:
            m = pattern.match(clause.text)
            if m:
                index.setdefault(m.group(1).upper(), clause.node_id)
    return index


# --- resolving a whole document --------------------------------------------


@dataclass
class DocStats:
    mentions: int = 0
    resolved: int = 0
    self_reference: int = 0
    cross_document: int = 0
    target_missing: int = 0


def resolve_document(clauses: list[Clause]) -> tuple[list[ReferenceEdge], DocStats]:
    """Build every exactly-resolvable edge for one document.

    Returns the edges plus a breakdown of what did NOT resolve, because the
    unresolved counts are the interesting output: cross_document is the fuzzy
    half's workload, and target_missing measures how much our heading detection
    is still missing.
    """
    index = section_index(clauses)
    edges: list[ReferenceEdge] = []
    stats = DocStats()
    seen: set[tuple[str, str, ReferenceType]] = set()

    for clause in clauses:
        for mention in find_mentions(clause.text):
            stats.mentions += 1
            ref_type = classify_reference_type(mention.window)

            if not mention.intra_document:
                # "Section 12 of the Agreement" -- no document named. Nothing
                # exact to match against; this is what embeddings are for.
                stats.cross_document += 1
                continue

            target = index.get(mention.number)
            if target is None:
                # The section exists in the contract but we never detected its
                # heading, so there is no node to point at. Honest failure.
                stats.target_missing += 1
                continue

            if target == clause.node_id:
                # "notwithstanding anything in this Section 13" written INSIDE
                # Section 13. Real and common; ReferenceEdge forbids self-loops,
                # and an edge from a node to itself carries no information.
                stats.self_reference += 1
                continue

            key = (clause.node_id, target, ref_type)
            if key in seen:
                continue  # the same clause citing "Section 4" three times
            seen.add(key)

            edges.append(
                ReferenceEdge(
                    source_node_id=clause.node_id,
                    target_node_id=target,
                    reference_type=ref_type,
                    resolution_method=ResolutionMethod.exact,
                    # exact means found-or-not-found; the schema enforces 1.0.
                    resolution_confidence=1.0,
                    resolver_model_version=RESOLVER_VERSION,
                )
            )
            stats.resolved += 1

    return edges, stats


# --- driver ----------------------------------------------------------------


def setup_logging() -> None:
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "logging.yaml"
    logging.config.dictConfig(yaml.safe_load(cfg_path.read_text()))


def run(limit: int | None, dry_run: bool, src: Path, batch: int = 20_000) -> dict:
    """Resolve every document, reading clauses from the extracted JSON on disk.

    WHY NOT FROM THE GRAPH: the first version called
    repo.clauses_for_document(doc_id) once per document -- 28,817 network round
    trips, each returning ~121 clauses to re-validate. Measured at 6 minutes for
    1,000 documents and 4% CPU, i.e. almost entirely idle waiting on Neo4j, which
    projects to about 3 hours for the full corpus.

    The same clauses are already on local disk, written by extract_html. Reading
    200 files took 0.07s, projecting to well under a minute for all 28,817. The
    graph is still where edges are WRITTEN; it was only the reads that were
    pointless.

    Edges are accumulated across documents and flushed in batches, rather than
    once per document, for the same reason.
    """
    totals = DocStats()
    written = 0
    pending: list[ReferenceEdge] = []

    files = sorted(src.glob("*.json"))
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"no JSON in {src} — run extract_html.py first")

    with GraphRepo() as repo:
        if not dry_run:
            # The resolver's OUTPUT changes between versions, so edges from an
            # earlier, worse resolver would otherwise linger forever.
            repo.delete_reference_edges()
            log.warning("cleared existing REFERENCES edges before re-resolving")

        for i, path in enumerate(files):
            payload = json.loads(path.read_text())
            clauses = [Clause(**c) for c in payload["clauses"]]
            edges, stats = resolve_document(clauses)

            totals.mentions += stats.mentions
            totals.resolved += stats.resolved
            totals.self_reference += stats.self_reference
            totals.cross_document += stats.cross_document
            totals.target_missing += stats.target_missing

            if not dry_run:
                pending.extend(edges)
                if len(pending) >= batch:
                    written += repo.save_reference_edges(pending)
                    log.info("flushed edges", extra={"edges": written, "documents": i + 1})
                    pending = []

        if pending and not dry_run:
            written += repo.save_reference_edges(pending)

        return {
            "documents": len(files),
            "mentions_found": totals.mentions,
            "resolved_exact": totals.resolved,
            "edges_written": written,
            "unresolved": {
                "cross_document (needs embeddings)": totals.cross_document,
                "self_reference (skipped by design)": totals.self_reference,
                "target_heading_never_detected": totals.target_missing,
            },
            "graph": repo.counts(),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="documents to process")
    ap.add_argument("--dry-run", action="store_true", help="count without writing edges")
    ap.add_argument("--src", type=Path, default=settings.processed_dir / "contracts")
    args = ap.parse_args()

    setup_logging()
    print(json.dumps(run(args.limit, args.dry_run, args.src), indent=2))


if __name__ == "__main__":
    main()
