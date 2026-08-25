"""Operational records: Citation, Correction, EvalRun.

These are not graph nodes -- they are the audit trail of what the system did and
what a human said about it. They are what turns this from a pipeline into a loop.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import Field, model_validator

from src.schemas.base import (
    FailureCategory,
    GitSha,
    NonEmptyStr,
    StrictModel,
    Track,
    utc_now,
)
from src.schemas.edges import VALID_NODE_PREFIXES


class Citation(StrictModel):
    """One item in an agent's citation trail.

    Not in the guide's field table, which lists `agent_citations` without saying
    what a citation IS. It has to be structured: Stage 2's scorer checks
    *citation faithfulness*, which means verifying the quoted text actually
    appears at that offset in that node. A free-text citation string cannot be
    checked mechanically, so the scorer would have nothing to score.
    """

    node_id: NonEmptyStr
    quoted_text: NonEmptyStr
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check(self) -> Citation:
        if not self.node_id.startswith(VALID_NODE_PREFIXES):
            raise ValueError(f"node_id must be prefixed with one of {VALID_NODE_PREFIXES}")
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must be set together or both omitted")
        if self.char_start is not None and self.char_end <= self.char_start:
            raise ValueError("char_end must be > char_start")
        return self


class Correction(StrictModel):
    """A reviewer's verdict on one agent answer -- the training signal for Stage 4.

    `failure_category` is the field that makes this actionable: it routes the
    correction to fact-propagation (extraction/resolution errors, fixable in the
    graph) versus DPO (reasoning errors, fixable only in the model).
    """

    case_id: NonEmptyStr
    track: Track
    question: NonEmptyStr

    agent_answer: str
    agent_citations: list[Citation] = Field(default_factory=list)
    corrected_answer: str
    corrected_citations: list[Citation] = Field(default_factory=list)

    # Guide §10 builds DPO pairs as (prompt, chosen = corrected reasoning trace,
    # rejected = agent's original trace) -- but the field table only stores
    # ANSWERS, not traces. Without these two fields Stage 4B has no chosen/
    # rejected pair to export, so they are captured here at review time. Optional
    # because a reviewer correcting only a citation need not rewrite a trace.
    agent_reasoning_trace: str | None = None
    corrected_reasoning_trace: str | None = None

    failure_category: FailureCategory
    reviewer_id: NonEmptyStr
    corrected_at: datetime = Field(default_factory=utc_now)
    graph_snapshot_id: NonEmptyStr  # which graph state the agent saw

    @model_validator(mode="after")
    def _check_something_changed(self) -> Correction:
        """A "correction" identical to the agent's output is an APPROVAL, and
        exporting it as a DPO pair would train the model that chosen == rejected.
        Approvals belong in a different record; reject them here.
        """
        if (
            self.corrected_answer == self.agent_answer
            and self.corrected_citations == self.agent_citations
        ):
            raise ValueError(
                "corrected output is identical to the agent's -- that is an approval, "
                "not a correction; it would produce a degenerate DPO pair"
            )
        return self

    @property
    def has_dpo_pair(self) -> bool:
        """Whether this record can become a preference pair (guide §10)."""
        return bool(self.agent_reasoning_trace and self.corrected_reasoning_trace)


class EvalRun(StrictModel):
    """One eval execution, pinned to the exact code and data that produced it.

    The three version fields together are what make a result reproducible: the
    same `git_commit_sha` + `dataset_version` + `adapter_version` can be replayed.
    A metric without them is a number in a notebook.
    """

    run_id: NonEmptyStr
    task_name: NonEmptyStr  # e.g. "clause_classification"
    track: Track | None = None  # None = spans both tracks
    model_version: NonEmptyStr
    adapter_version: str | None = None  # None = base model, no DPO adapter
    dataset_version: NonEmptyStr  # DVC hash/tag
    git_commit_sha: GitSha
    timestamp: datetime = Field(default_factory=utc_now)
    metrics: dict[str, float] = Field(default_factory=dict)
