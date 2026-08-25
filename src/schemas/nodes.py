"""Content nodes: Clause (Track A) and Sheet (Track B)."""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar

from pydantic import Field, model_validator

from src.schemas.base import GraphNode, NonEmptyStr, SheetType


class Clause(GraphNode):
    """A contract clause/section extracted from HTML.

    Anchored by character offsets, NOT bbox/page_number: MCC contracts are
    styled HTML with no coordinate system, so those fields would be permanently
    null. `char_start`/`char_end` also happen to match CUAD's `answer_start`
    annotation format, which makes the gold set directly scoreable against
    these nodes -- a bbox schema could not be scored against CUAD at all.
    """

    NODE_PREFIX: ClassVar[str] = "clause_"

    text: NonEmptyStr
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    dom_path: NonEmptyStr  # e.g. "body>div:nth-of-type(3)>p:nth-of-type(2)"
    section_heading: str | None = None

    # Supersession is what makes the graph temporal rather than a flat dump:
    # an amended clause is not deleted, it is marked superseded and linked.
    is_superseded: bool = False
    superseded_by: str | None = None
    superseded_at: datetime | None = None

    @model_validator(mode="after")
    def _check_offsets_and_supersession(self) -> Clause:
        if self.char_end <= self.char_start:
            raise ValueError(f"char_end ({self.char_end}) must be > char_start ({self.char_start})")
        if len(self.text) != self.char_end - self.char_start:
            raise ValueError(
                f"text length ({len(self.text)}) does not match the offset span "
                f"({self.char_end - self.char_start}); the citation anchor would be wrong"
            )

        # All three supersession fields move together, or the graph ends up with
        # clauses flagged superseded that point at nothing.
        if self.is_superseded:
            if self.superseded_by is None or self.superseded_at is None:
                raise ValueError("is_superseded=True requires both superseded_by and superseded_at")
            if not self.superseded_by.startswith(self.NODE_PREFIX):
                raise ValueError(f"superseded_by must be a clause id ({self.NODE_PREFIX}...)")
            if self.superseded_by == self.node_id:
                raise ValueError("a clause cannot supersede itself")
        elif self.superseded_by is not None or self.superseded_at is not None:
            raise ValueError("supersession fields set while is_superseded=False")

        return self


class Sheet(GraphNode):
    """One page of an architectural planset, extracted by VLM.

    `dimensions` values are inches -- fixed unit, not carried per-value, because
    the rule engine (src/rules/) compares against ICC thresholds in inches and a
    mixed-unit dict is how you get a stair that passes in cm and fails in inches.
    """

    NODE_PREFIX: ClassVar[str] = "sheet_"

    sheet_type: SheetType
    planset_id: NonEmptyStr
    page_number: int = Field(ge=1)  # real here: PDFs do have pages
    dimensions: dict[str, float] = Field(default_factory=dict)
    callouts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_dimensions(self) -> Sheet:
        for name, value in self.dimensions.items():
            if value <= 0:
                raise ValueError(f"dimension {name!r} must be positive (inches), got {value}")
        return self
