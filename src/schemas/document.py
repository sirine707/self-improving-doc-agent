"""Document node -- one per source file, shared base for both tracks."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field, model_validator

from src.schemas.base import (
    Confidence,
    DocType,
    ExtractionMethod,
    NonEmptyStr,
    Sha256,
    StrictModel,
    Track,
    utc_now,
)


class Document(StrictModel):
    """The shared base record both Clause and Sheet hang off of.

    `checksum` is what makes re-ingestion idempotent: same bytes -> same
    checksum -> skip. Without it, a re-run silently duplicates every node.
    """

    doc_id: NonEmptyStr
    doc_type: DocType
    track: Track
    source_filename: NonEmptyStr
    ingestion_timestamp: datetime = Field(default_factory=utc_now)
    version: int = Field(default=1, ge=1)
    checksum: Sha256
    extraction_method: ExtractionMethod

    # Both nullable because they are meaningful for exactly one extraction path.
    # HTML has no pages and no OCR; a PDF read by a VLM has both.
    page_count: int | None = Field(default=None, ge=1)
    ocr_confidence: Confidence | None = None

    @model_validator(mode="after")
    def _check_track_and_method_agree(self) -> Document:
        """Encode the guide's routing rules as executable invariants.

        Note what is NOT asserted: that track=contracts implies the HTML parser.
        The 6 `application/pdf` rows in the MCC corpus are contracts extracted by
        VLM, so that rule would reject real data. The genuine invariant is
        between doc_type and extraction_method -- a deterministic HTML parser
        cannot read a PDF, regardless of which corpus it came from.
        """
        if self.doc_type is DocType.pdf and self.extraction_method is not ExtractionMethod.vlm:
            raise ValueError(
                "a PDF cannot be parsed by the HTML partitioner; "
                "route application/pdf rows to the VLM path (guide §6)"
            )
        if self.track is Track.blueprint and self.extraction_method is not ExtractionMethod.vlm:
            raise ValueError("blueprint track is visual: extraction_method must be vlm")

        # Page/OCR fields track the extraction METHOD, not the track.
        if self.extraction_method is ExtractionMethod.html_partitioner:
            if self.ocr_confidence is not None:
                raise ValueError("ocr_confidence must be None for html_partitioner (no OCR ran)")
            if self.page_count is not None:
                raise ValueError("page_count must be None for HTML (no coordinate/page system)")
        elif self.extraction_method is ExtractionMethod.vlm and self.page_count is None:
            raise ValueError("page_count is required for the VLM path (pages were rasterized)")

        return self
