"""Reference edges -- the cross-reference graph that makes this more than search."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field, model_validator

from src.schemas.base import (
    Confidence,
    NonEmptyStr,
    ReferenceType,
    ResolutionMethod,
    StrictModel,
    utc_now,
)

# Both node kinds are valid edge endpoints; the prefix tells you which.
VALID_NODE_PREFIXES = ("clause_", "sheet_")


class ReferenceEdge(StrictModel):
    """A resolved reference from one node to another.

    `resolution_method` + `resolution_confidence` exist so a low-confidence
    fuzzy match can be reviewed or filtered later. An unlabeled edge is
    indistinguishable from a certain one, which makes the whole graph suspect.
    """

    source_node_id: NonEmptyStr
    target_node_id: NonEmptyStr
    reference_type: ReferenceType
    resolution_method: ResolutionMethod
    resolution_confidence: Confidence
    resolved_at: datetime = Field(default_factory=utc_now)
    resolver_model_version: NonEmptyStr

    @model_validator(mode="after")
    def _check_endpoints_and_confidence(self) -> ReferenceEdge:
        for field in ("source_node_id", "target_node_id"):
            value = getattr(self, field)
            if not value.startswith(VALID_NODE_PREFIXES):
                raise ValueError(
                    f"{field} must be prefixed with one of {VALID_NODE_PREFIXES}, got {value!r}"
                )
        if self.source_node_id == self.target_node_id:
            raise ValueError("a node cannot reference itself")

        # An exact match is either found or not found -- there is no 0.6 exact
        # match. Allowing one would let fuzzy results masquerade as certain.
        if self.resolution_method is ResolutionMethod.exact and self.resolution_confidence != 1.0:
            raise ValueError(
                f"resolution_method=exact implies confidence 1.0, "
                f"got {self.resolution_confidence}; use fuzzy for uncertain matches"
            )
        return self
