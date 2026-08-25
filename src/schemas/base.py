"""Shared vocabulary for every record in the project.

Enums live here rather than as bare strings because a typo in a string literal
("blueprnt") is a silent data-quality bug that surfaces weeks later as a query
returning nothing. An enum makes it an import-time error.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


def utc_now() -> datetime:
    """Timezone-aware UTC. Naive datetimes compared across machines are a trap."""
    return datetime.now(timezone.utc)


# --- Constrained scalar types, reused across models -------------------------

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
GitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


# --- Enums -----------------------------------------------------------------


class Track(str, Enum):
    """Which corpus/domain a record belongs to (guide: two-track architecture)."""

    contracts = "contracts"
    blueprint = "blueprint"


class DocType(str, Enum):
    """Source media type, mirroring MCC metadata.csv `content_type` values."""

    html = "text/html"
    pdf = "application/pdf"


class ExtractionMethod(str, Enum):
    """How a document's content was recovered.

    Deliberately ORTHOGONAL to Track. The 6 `application/pdf` rows inside the
    MCC (contracts) corpus are Track A by domain but must be extracted with the
    VLM path -- so `track=contracts, extraction_method=vlm` is a valid, expected
    combination. Collapsing these two fields into one would make those 6 rows
    unrepresentable, which is exactly how they end up silently dropped.
    """

    html_partitioner = "html_partitioner"  # deterministic, no model call
    vlm = "vlm"  # rasterize -> vision model


class SheetType(str, Enum):
    """Architectural sheet categories (Track B)."""

    floorplan = "floorplan"
    framing = "framing"
    elevation = "elevation"
    electrical = "electrical"
    concrete = "concrete"
    stairs_porch = "stairs_porch"
    bill_of_materials = "bill_of_materials"
    other = "other"


class ReferenceType(str, Enum):
    cites = "cites"
    supersedes = "supersedes"
    amends = "amends"
    references_detail = "references_detail"  # Track B: sheet -> sheet


class ResolutionMethod(str, Enum):
    exact = "exact"  # explicit id/citation matched via Neo4j lookup
    fuzzy = "fuzzy"  # implicit reference matched via Qdrant embedding search


class FailureCategory(str, Enum):
    """Why an agent answer needed correcting -- the label that makes Stage 4
    actionable. Without it you know the agent was wrong but not which component
    to fix."""

    extraction = "extraction"
    resolution = "resolution"
    reasoning = "reasoning"


# --- Model bases -----------------------------------------------------------


class StrictModel(BaseModel):
    """`extra="forbid"` is the important part: it turns a misspelled field into a
    loud error instead of a silently ignored value. `validate_assignment` keeps
    that guarantee after construction, not just at parse time.
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=False,
    )


class GraphNode(StrictModel):
    """Common shape for anything written as a Neo4j node.

    Carries the provenance trio the guide requires on every record: when it was
    produced, by which model version, and with what confidence.
    """

    # Subclasses set this; the validator below enforces it on node_id.
    NODE_PREFIX: ClassVar[str]

    node_id: NonEmptyStr
    doc_id: NonEmptyStr
    extracted_at: datetime = Field(default_factory=utc_now)
    extractor_model_version: NonEmptyStr
    confidence_score: Confidence

    @field_validator("node_id")
    @classmethod
    def _enforce_prefix(cls, v: str) -> str:
        """Neo4j `IS UNIQUE` constraints are per-label, so an unprefixed id could
        exist on both :Clause and :Sheet. Reference edges resolve by raw node_id
        across labels, so that collision would silently mis-link two documents.
        Enforcing the prefix here makes the convention impossible to forget --
        it is checked at construction, not documented in a comment.
        """
        prefix = cls.NODE_PREFIX
        if not v.startswith(prefix):
            raise ValueError(f"{cls.__name__}.node_id must start with {prefix!r}, got {v!r}")
        if len(v) <= len(prefix):
            raise ValueError(f"{cls.__name__}.node_id needs content after the {prefix!r} prefix")
        return v
