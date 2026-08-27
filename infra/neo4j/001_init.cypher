// ============================================================================
// 001_init.cypher -- one-time database setup. Run BEFORE loading any data.
//
// WHAT THIS FILE IS
//   Two kinds of statement, and nothing else:
//     CONSTRAINT = a rule the database enforces and refuses to break.
//     INDEX      = a lookup shortcut, like the index at the back of a book.
//
//   "IF NOT EXISTS" on every statement means this file is safe to run twice.
//   Re-running it changes nothing. That is what makes it a migration rather
//   than a one-off script.
//
// HOW TO RUN IT
//   docker compose exec neo4j \
//     cypher-shell -u neo4j -p "$NEO4J_PASSWORD" -f /migrations/001_init.cypher
//   (docker-compose.yml mounts ./infra/neo4j at /migrations inside the container)
//
// ONE IMPORTANT LIMITATION
//   Neo4j Community Edition cannot enforce "this field must not be empty" --
//   property existence constraints are an Enterprise-only feature. Verified:
//     "Property existence constraint requires Neo4j Enterprise Edition."
//   So this database will happily accept a Clause with no text and no
//   extractor_model_version. NOTHING HERE CHECKS THAT. The only thing standing
//   between bad data and the graph is the Pydantic validation in src/schemas,
//   applied on the way in through the repository layer. That is why the schemas
//   were written first.
// ============================================================================


// ---------------------------------------------------------------------------
// Document -- one per source file (a .htm contract, or a .PDF sheet)
// ---------------------------------------------------------------------------

// Rule: no two documents share a doc_id.
// Also the performance fix that matters most here. graph_repo will run
// MERGE (d:Document {doc_id: $doc_id}) for every one of 28,817 documents.
// Without this constraint, each MERGE scans every Document already loaded, so
// the import slows down as it goes. The constraint gives MERGE a direct lookup.
CREATE CONSTRAINT document_doc_id_unique IF NOT EXISTS
FOR (d:Document) REQUIRE d.doc_id IS UNIQUE;

// Shortcut: find a document by the fingerprint of its bytes.
// This is what makes re-running ingestion safe -- "have I already loaded this
// exact file?" is a checksum lookup. It is the reason Document has a checksum
// field at all.
CREATE INDEX document_checksum_idx IF NOT EXISTS
FOR (d:Document) ON (d.checksum);


// ---------------------------------------------------------------------------
// Clause -- a section of contract text (Track A)
// ---------------------------------------------------------------------------

// Rule: no two clauses share a node_id.
// Named clause_* rather than the guide's generic node_id_unique because
// constraint names in Neo4j are global to the database, not per-label -- so a
// generic name is both ambiguous and blocks reuse for a future node type.
CREATE CONSTRAINT clause_node_id_unique IF NOT EXISTS
FOR (c:Clause) REQUIRE c.node_id IS UNIQUE;

// Shortcut: all clauses belonging to one document.
// The single most common query in the project -- every citation, every
// agent answer, every review screen needs it.
CREATE INDEX clause_doc_id_idx IF NOT EXISTS
FOR (c:Clause) ON (c.doc_id);

// Shortcut: find a clause by its heading, e.g. "Section 4.2".
// This serves the EXACT half of reference resolution (guide §6). The fuzzy half
// is Qdrant's job, not this database's.
CREATE INDEX clause_section_heading_idx IF NOT EXISTS
FOR (c:Clause) ON (c.section_heading);


// ---------------------------------------------------------------------------
// Sheet -- one page of an architectural planset (Track B, not yet built)
// ---------------------------------------------------------------------------

CREATE CONSTRAINT sheet_node_id_unique IF NOT EXISTS
FOR (s:Sheet) REQUIRE s.node_id IS UNIQUE;

// Shortcut: all sheets in one planset -- Track B's equivalent of
// clause_doc_id_idx above.
CREATE INDEX sheet_planset_id_idx IF NOT EXISTS
FOR (s:Sheet) ON (s.planset_id);


// ---------------------------------------------------------------------------
// REFERENCES -- the links between nodes
// ---------------------------------------------------------------------------
// One relationship type carrying reference_type as a property, rather than four
// separate types (AMENDS / SUPERSEDES / CITES / REFERENCES_DETAIL). This keeps
// the graph a 1:1 match for the ReferenceEdge model in src/schemas, so
// graph_repo needs no translation layer.

// Shortcut: find weak links.
// Serves the Stage 3 review query -- "show me every low-confidence match so a
// human can check it." Without it, that means reading every link in the graph.
CREATE INDEX reference_confidence_idx IF NOT EXISTS
FOR ()-[r:REFERENCES]-() ON (r.resolution_confidence);


// ---------------------------------------------------------------------------
// Shared :Node label — added after measuring, not by design
// ---------------------------------------------------------------------------
// Reference edges resolve endpoints by node_id ACROSS types (a Clause may point
// at a Sheet), so graph_repo matched them without a label:
//
//   MATCH (source {node_id: $id})
//
// Neo4j cannot use a per-label index for a label-less pattern, so that became an
// AllNodesScan -- estimated 616 BILLION rows against 3.48M nodes, two scans per
// edge written. Invisible at 103k nodes; fatal at 3.5M.
//
// A shared label both types carry gives the cross-type match an index to use.
// The per-label uniqueness constraints above still stand; this is purely an
// access path.
CREATE CONSTRAINT node_shared_id_unique IF NOT EXISTS
FOR (n:Node) REQUIRE n.node_id IS UNIQUE;
