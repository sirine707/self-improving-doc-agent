"""Integration tests for the Neo4j repository layer.

These need a live database, so they skip rather than fail when the stack is
down -- CI without Docker should report "skipped", not "broken".

Every test writes under a TEST_ prefix and cleans up after itself, so running
the suite never disturbs loaded corpus data.
"""

from __future__ import annotations

import pytest

from src.schemas import (
    Clause,
    DocType,
    Document,
    ExtractionMethod,
    ReferenceEdge,
    ReferenceType,
    ResolutionMethod,
    Track,
)


def _neo4j_available() -> bool:
    try:
        from src.ingestion.graph_repo import GraphRepo

        with GraphRepo() as repo:
            repo._run("RETURN 1")
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _neo4j_available(), reason="Neo4j not reachable")

DOC_ID = "TEST_doc_1"


@pytest.fixture
def repo():
    from src.ingestion.graph_repo import GraphRepo

    with GraphRepo() as r:
        r._run(
            "MATCH (n) WHERE n.doc_id STARTS WITH 'TEST_' OR n.node_id STARTS WITH 'clause_TEST_' "
            "DETACH DELETE n"
        )
        yield r
        r._run(
            "MATCH (n) WHERE n.doc_id STARTS WITH 'TEST_' OR n.node_id STARTS WITH 'clause_TEST_' "
            "DETACH DELETE n"
        )


def make_document(**kw) -> Document:
    base = dict(
        doc_id=DOC_ID,
        doc_type=DocType.html,
        track=Track.contracts,
        source_filename="test.htm",
        checksum="a" * 64,
        extraction_method=ExtractionMethod.html_partitioner,
    )
    return Document(**{**base, **kw})


def make_clause(idx: int = 0, text: str = "Employee shall not compete.", **kw) -> Clause:
    base = dict(
        node_id=f"clause_TEST_{idx:03d}",
        doc_id=DOC_ID,
        text=text,
        char_start=idx * 1000,
        char_end=idx * 1000 + len(text),
        dom_path=f"body>p:nth-of-type({idx + 1})",
        extractor_model_version="test@1",
        confidence_score=1.0,
    )
    return Clause(**{**base, **kw})


def test_document_round_trips(repo):
    repo.save_document(make_document())
    rows = repo._run("MATCH (d:Document {doc_id: $i}) RETURN d", i=DOC_ID)
    assert len(rows) == 1
    # Enums must be stored as their string value, not a Python repr.
    assert rows[0]["d"]["track"] == "contracts"
    assert rows[0]["d"]["extraction_method"] == "html_partitioner"


def test_saving_twice_does_not_duplicate(repo):
    """MERGE, not CREATE. Re-running ingestion must be safe -- this is the
    property the whole pipeline's re-runnability rests on."""
    doc = make_document()
    repo.save_document(doc)
    repo.save_document(doc)
    repo.save_clauses([make_clause(0), make_clause(1)])
    repo.save_clauses([make_clause(0), make_clause(1)])

    counts = repo.counts()
    docs = repo._run("MATCH (d:Document {doc_id: $i}) RETURN count(d) AS n", i=DOC_ID)
    assert docs[0]["n"] == 1
    assert len(repo.clauses_for_document(DOC_ID)) == 2
    assert counts["clauses"] >= 2


def test_resaving_with_changed_checksum_updates_not_duplicates(repo):
    """A re-extraction of a modified file should UPDATE the node. MERGE with an
    inline property map would have created a second Document instead."""
    repo.save_document(make_document(checksum="a" * 64))
    repo.save_document(make_document(checksum="b" * 64))
    rows = repo._run("MATCH (d:Document {doc_id: $i}) RETURN d.checksum AS c", i=DOC_ID)
    assert len(rows) == 1
    assert rows[0]["c"] == "b" * 64


def test_clause_is_linked_to_its_document(repo):
    repo.save_document(make_document())
    repo.save_clauses([make_clause(0)])
    rows = repo._run(
        "MATCH (:Document {doc_id: $i})-[:HAS_CLAUSE]->(c:Clause) RETURN count(c) AS n", i=DOC_ID
    )
    assert rows[0]["n"] == 1


def test_clause_without_its_document_is_not_silently_linked(repo):
    """save_clause MATCHes the Document rather than MERGEing it. A clause whose
    document was never saved is a caller bug; inventing an empty Document node
    would hide it."""
    repo.save_clauses([make_clause(0)])  # no save_document first
    orphans = repo._run(
        "MATCH (c:Clause {node_id: 'clause_TEST_000'}) "
        "WHERE NOT (:Document)-[:HAS_CLAUSE]->(c) RETURN count(c) AS n"
    )
    assert orphans[0]["n"] == 1
    assert repo._run("MATCH (d:Document {doc_id: $i}) RETURN count(d) AS n", i=DOC_ID)[0]["n"] == 0


def test_clauses_come_back_in_document_order(repo):
    repo.save_document(make_document())
    repo.save_clauses([make_clause(2), make_clause(0), make_clause(1)])
    starts = [c.char_start for c in repo.clauses_for_document(DOC_ID)]
    assert starts == sorted(starts)


def test_datetime_survives_the_round_trip(repo):
    """Neo4j returns its own DateTime type, which Pydantic rejects. The
    repository converts at the boundary; without that, every read fails."""
    from datetime import datetime

    repo.save_document(make_document())
    original = make_clause(0)
    repo.save_clauses([original])
    fetched = repo.get_clause(original.node_id)
    assert isinstance(fetched.extracted_at, datetime)
    assert fetched.extracted_at.year == original.extracted_at.year


def test_find_clauses_by_heading(repo):
    """Heading values are namespaced to the test.

    A first version asserted on "4 Governing Law" and found 13 clauses instead
    of 1 -- 12 of them real corpus data already loaded in the same database.
    An integration test that shares a database must not assert on values the
    corpus also uses, or it passes or fails depending on what was loaded last.
    """
    repo.save_document(make_document())
    repo.save_clauses(
        [
            make_clause(0, section_heading="TEST_HEADING_governing_law"),
            make_clause(1, section_heading="TEST_HEADING_notices"),
        ]
    )
    hits = repo.find_clauses_by_heading("TEST_HEADING_governing_law")
    assert len(hits) == 1
    assert hits[0].section_heading == "TEST_HEADING_governing_law"
    assert hits[0].node_id == "clause_TEST_000"

    # And the other heading is not returned by the same query.
    assert repo.find_clauses_by_heading("TEST_HEADING_notices")[0].node_id == "clause_TEST_001"


def test_reference_edge_between_clauses(repo):
    repo.save_document(make_document())
    repo.save_clauses([make_clause(0), make_clause(1)])
    edge = ReferenceEdge(
        source_node_id="clause_TEST_001",
        target_node_id="clause_TEST_000",
        reference_type=ReferenceType.amends,
        resolution_method=ResolutionMethod.exact,
        resolution_confidence=1.0,
        resolver_model_version="test@1",
    )
    repo.save_reference_edge(edge)
    rows = repo._run(
        "MATCH (:Clause {node_id: 'clause_TEST_001'})-[r:REFERENCES]->"
        "(:Clause {node_id: 'clause_TEST_000'}) RETURN r.reference_type AS t, "
        "r.resolution_confidence AS c"
    )
    assert rows[0]["t"] == "amends"
    assert rows[0]["c"] == 1.0


def test_save_clauses_empty_is_a_noop(repo):
    assert repo.save_clauses([]) == 0
