"""Pydantic models for every persisted object in the project.

Single import surface, so downstream code writes
`from src.schemas import Clause` and never depends on which module a model
happens to live in.

Grouping: base.py = shared enums/types, document.py + nodes.py = graph nodes,
edges.py = graph edges, records.py = operational audit records.
"""

from src.schemas.base import (
    Confidence,
    DocType,
    ExtractionMethod,
    FailureCategory,
    GitSha,
    GraphNode,
    NonEmptyStr,
    ReferenceType,
    ResolutionMethod,
    Sha256,
    SheetType,
    StrictModel,
    Track,
    utc_now,
)
from src.schemas.document import Document
from src.schemas.edges import VALID_NODE_PREFIXES, ReferenceEdge
from src.schemas.nodes import Clause, Sheet
from src.schemas.records import Citation, Correction, EvalRun

# The six persisted models, in the order the guide's §1 table lists them.
PERSISTED_MODELS = (Document, Clause, Sheet, ReferenceEdge, Correction, EvalRun)

__all__ = [
    "PERSISTED_MODELS",
    "VALID_NODE_PREFIXES",
    "Citation",
    "Clause",
    "Confidence",
    "Correction",
    "DocType",
    "Document",
    "EvalRun",
    "ExtractionMethod",
    "FailureCategory",
    "GitSha",
    "GraphNode",
    "NonEmptyStr",
    "ReferenceEdge",
    "ReferenceType",
    "ResolutionMethod",
    "Sha256",
    "Sheet",
    "SheetType",
    "StrictModel",
    "Track",
    "utc_now",
]
