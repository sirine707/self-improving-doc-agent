"""The only module in the project that contains runtime Cypher.

WHY A REPOSITORY LAYER (guide §6)
    The alternative is Cypher scattered across the extractor, the agent's tools,
    the review UI and the propagation worker. Rename one property and you are
    grepping four files hoping you found them all -- and the one you miss is in
    the Celery worker, failing silently. One module means one place to change.

    The specific payoff for this project is Stage 4A: the propagation worker has
    to re-query and update nodes after a correction. With the writes here, it
    calls the same functions the extractor did instead of reimplementing them.

TWO CONVENTIONS, ENFORCED HERE
    MERGE, never CREATE. Re-running ingestion must not duplicate anything.
    Parameters ($doc_id), never f-strings. A contract containing a quote
    character would break an interpolated query, and Neo4j caches query plans
    per parameterised statement, so it is faster too.

WHAT THIS LAYER ASSUMES
    That its input is already valid. Callers pass Pydantic models from
    src.schemas, not dicts, so the validation happened at construction. This
    matters because Neo4j Community Edition cannot enforce required properties
    (Enterprise-only), making these models the only guard against half-formed
    nodes reaching the graph
"""

from __future__ import annotations

import logging
from enum import Enum
from types import TracebackType
from typing import Any

from neo4j import Driver, GraphDatabase
from neo4j.time import Date, DateTime

from config.settings import settings
from src.schemas import Clause, Document, ReferenceEdge

log = logging.getLogger("src.ingestion.graph_repo")


def _props(model: Document | Clause | ReferenceEdge) -> dict[str, Any]:
    """Flatten a Pydantic model into Neo4j-storable properties.

    Enums become their string value and datetimes stay native (so Cypher can do
    real date comparisons rather than string ones). Neo4j properties must be
    primitives or arrays of primitives -- it cannot store a nested map, which is
    why Sheet is not handled in this module yet; its `dimensions` field is a
    dict and needs an explicit encoding decision rather than a silent failure.
    """
    out: dict[str, Any] = {}
    for key, value in model.model_dump().items():
        out[key] = value.value if isinstance(value, Enum) else value
    return out


def _from_node(node: dict[str, Any]) -> dict[str, Any]:
    """Convert Neo4j-native values back to Python ones for Pydantic.

    Datetimes are stored as neo4j.time.DateTime deliberately -- that is what
    lets Cypher do real temporal comparisons ("clauses extracted since Monday")
    instead of comparing ISO strings. The cost is that reads must convert back,
    since neo4j.time.DateTime is not a datetime.datetime and Pydantic rejects
    it. Converting here keeps that detail inside the repository, which is the
    whole point of having one.
    """
    return {
        key: value.to_native() if isinstance(value, (DateTime, Date)) else value
        for key, value in node.items()
    }


class GraphRepo:
    """Write and read the Neo4j graph. Use as a context manager."""

    def __init__(self, driver: Driver | None = None, database: str | None = None) -> None:
        self._owns_driver = driver is None
        self._driver = driver or GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        )
        self._database = database or settings.neo4j_database

    # --- lifecycle ---------------------------------------------------------

    def __enter__(self) -> GraphRepo:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_driver:
            self._driver.close()

    def _run(self, cypher: str, **params: Any):
        with self._driver.session(database=self._database) as session:
            return session.run(cypher, **params).data()

    # --- writes ------------------------------------------------------------

    def save_document(self, document: Document) -> None:
        """MERGE on doc_id, then SET every property.

        MERGE-then-SET rather than MERGE with an inline map: an inline map makes
        doc_id part of the match pattern for all properties, so a re-ingested
        document with a changed checksum would create a SECOND node instead of
        updating the first.
        """
        self._run(
            """
            MERGE (d:Document {doc_id: $doc_id})
            SET d += $props
            """,
            doc_id=document.doc_id,
            props=_props(document),
        )

    def save_clause(self, clause: Clause) -> None:
        """Write a clause and attach it to its document in one statement.

        The MATCH on Document is deliberate rather than a MERGE: a clause whose
        document was never saved is a bug in the caller, and MERGE would paper
        over it by inventing an empty Document node. This way the relationship
        count reveals the problem.
        """
        self._run(
            """
            MERGE (c:Clause {node_id: $node_id})
            SET c:Node, c += $props
            WITH c
            MATCH (d:Document {doc_id: $doc_id})
            MERGE (d)-[:HAS_CLAUSE]->(c)
            """,
            node_id=clause.node_id,
            doc_id=clause.doc_id,
            props=_props(clause),
        )

    def save_clauses(self, clauses: list[Clause]) -> int:
        """Batch write via UNWIND -- one round trip instead of one per clause.

        At 583 clauses for 10 documents, the full corpus is order 10^6 clauses.
        One network round trip each would dominate the runtime entirely.
        """
        if not clauses:
            return 0
        rows = [{"node_id": c.node_id, "doc_id": c.doc_id, "props": _props(c)} for c in clauses]
        self._run(
            """
            UNWIND $rows AS row
            MERGE (c:Clause {node_id: row.node_id})
            SET c:Node, c += row.props
            WITH c, row
            MATCH (d:Document {doc_id: row.doc_id})
            MERGE (d)-[:HAS_CLAUSE]->(c)
            """,
            rows=rows,
        )
        return len(clauses)

    def save_reference_edge(self, edge: ReferenceEdge) -> None:
        """One REFERENCES relationship type carrying reference_type as a property,
        matching the ReferenceEdge model 1:1 so no translation layer is needed.

        Endpoints are matched, not merged: a reference to a node that does not
        exist is a resolution bug worth surfacing, not a node to invent.

        The :Node label on both endpoints is load-bearing. Matching label-lessly
        (so a Clause could point at a Sheet) meant Neo4j had no index to use and
        planned an AllNodesScan -- estimated 616 BILLION rows against 3.48M
        nodes, twice per edge. Fine at 103k nodes, fatal at 3.5M. :Node is a
        shared label both types carry, so the cross-type match keeps working AND
        becomes an index seek.
        """
        self._run(
            """
            MATCH (source:Node {node_id: $source_node_id})
            MATCH (target:Node {node_id: $target_node_id})
            MERGE (source)-[r:REFERENCES {reference_type: $reference_type}]->(target)
            SET r += $props
            """,
            source_node_id=edge.source_node_id,
            target_node_id=edge.target_node_id,
            reference_type=edge.reference_type.value,
            props=_props(edge),
        )

    def wipe(self, batch_size: int = 10_000) -> None:
        """Delete every node and relationship, in batches.

        A plain `MATCH (n) DETACH DELETE n` is ONE transaction holding every
        deletion in memory. At 186k nodes that exceeded Neo4j's transaction
        memory limit outright:

            MemoryPoolOutOfMemoryError: The allocation of an extra 2.0 MiB would
            use more than the limit 716.8 MiB. dbms.memory.transaction.total.max

        CALL { ... } IN TRANSACTIONS commits each batch separately, so peak
        memory stays flat regardless of graph size. It must run as an implicit
        (auto-commit) transaction, which session.run provides.

        Destructive by design -- only the loader's --wipe flag calls it.
        """
        self._run(f"""
            MATCH (n)
            CALL (n) {{ DETACH DELETE n }} IN TRANSACTIONS OF {batch_size} ROWS
            """)

    def save_reference_edges(self, edges: list[ReferenceEdge]) -> int:
        """Batch write via UNWIND -- one round trip instead of one per edge.

        The unbatched version took 9 minutes to write 10,317 edges at 5% CPU:
        essentially all of it was network round trips to Neo4j, not work.
        """
        if not edges:
            return 0
        rows = [
            {
                "source_node_id": e.source_node_id,
                "target_node_id": e.target_node_id,
                "reference_type": e.reference_type.value,
                "props": _props(e),
            }
            for e in edges
        ]
        self._run(
            """
            UNWIND $rows AS row
            MATCH (source:Node {node_id: row.source_node_id})
            MATCH (target:Node {node_id: row.target_node_id})
            MERGE (source)-[r:REFERENCES {reference_type: row.reference_type}]->(target)
            SET r += row.props
            """,
            rows=rows,
        )
        return len(edges)

    def delete_reference_edges(self) -> None:
        """Drop every REFERENCES edge, leaving nodes intact.

        Resolution is re-runnable: the resolver changes far more often than the
        extractor, and re-resolving should not mean re-loading 103k clauses.
        Batched for the same reason wipe() is.
        """
        self._run("""
            MATCH ()-[r:REFERENCES]->()
            CALL (r) { DELETE r } IN TRANSACTIONS OF 10000 ROWS
            """)

    # --- reads -------------------------------------------------------------

    def get_clause(self, node_id: str) -> Clause | None:
        rows = self._run("MATCH (c:Clause {node_id: $node_id}) RETURN c", node_id=node_id)
        return Clause(**_from_node(rows[0]["c"])) if rows else None

    def clauses_for_document(self, doc_id: str) -> list[Clause]:
        """Ordered by position in the document, which is what a reviewer reads."""
        rows = self._run(
            """
            MATCH (:Document {doc_id: $doc_id})-[:HAS_CLAUSE]->(c:Clause)
            RETURN c ORDER BY c.char_start
            """,
            doc_id=doc_id,
        )
        return [Clause(**_from_node(r["c"])) for r in rows]

    def find_clauses_by_heading(self, heading: str) -> list[Clause]:
        """The exact half of reference resolution (guide §6). Backed by
        clause_section_heading_idx from the migration."""
        rows = self._run("MATCH (c:Clause {section_heading: $heading}) RETURN c", heading=heading)
        return [Clause(**_from_node(r["c"])) for r in rows]

    def counts(self) -> dict[str, int]:
        rows = self._run("""
            CALL () {MATCH (d:Document) RETURN count(d) AS documents}
            CALL () {MATCH (c:Clause) RETURN count(c) AS clauses}
            CALL () {MATCH ()-[r:HAS_CLAUSE]->() RETURN count(r) AS has_clause}
            CALL () {MATCH ()-[r:REFERENCES]->() RETURN count(r) AS references}
            RETURN documents, clauses, has_clause, references
            """)
        return rows[0]
