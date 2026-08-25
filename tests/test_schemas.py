"""Every invariant in src/schemas has a test that proves it rejects bad data.

A validator with no test is a validator you assume works. These are cheap to
run (no infra, no network) and they document the rules better than prose does.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schemas import (
    Citation,
    Clause,
    Correction,
    DocType,
    Document,
    EvalRun,
    ExtractionMethod,
    FailureCategory,
    ReferenceEdge,
    ReferenceType,
    ResolutionMethod,
    Sheet,
    SheetType,
    Track,
)

SHA = "a" * 64
GITSHA = "b" * 40


def make_clause(**kw):
    base = dict(
        node_id="clause_001",
        doc_id="doc_001",
        extractor_model_version="html_partitioner@0.14",
        confidence_score=0.9,
        text="Employee shall not compete.",
        char_start=100,
        char_end=100 + len("Employee shall not compete."),
        dom_path="body>div:nth-of-type(2)>p:nth-of-type(1)",
    )
    return Clause(**{**base, **kw})


# --- Clause ----------------------------------------------------------------


def test_clause_happy_path():
    c = make_clause()
    assert c.char_end - c.char_start == len(c.text)
    assert c.is_superseded is False


def test_clause_rejects_missing_prefix():
    with pytest.raises(ValidationError, match="must start with 'clause_'"):
        make_clause(node_id="001")


def test_clause_rejects_prefix_with_no_content():
    with pytest.raises(ValidationError, match="needs content after"):
        make_clause(node_id="clause_")


def test_clause_rejects_inverted_offsets():
    with pytest.raises(ValidationError, match="must be > char_start"):
        make_clause(char_start=50, char_end=10)


def test_clause_rejects_text_span_mismatch():
    """The anchor the citation scorer depends on -- a mismatch means every
    citation into this clause points at the wrong characters."""
    with pytest.raises(ValidationError, match="does not match the offset span"):
        make_clause(char_start=0, char_end=5)


def test_clause_supersession_fields_move_together():
    with pytest.raises(ValidationError, match="requires both superseded_by"):
        make_clause(is_superseded=True)
    with pytest.raises(ValidationError, match="while is_superseded=False"):
        make_clause(superseded_by="clause_002")


def test_clause_cannot_supersede_itself():
    with pytest.raises(ValidationError, match="cannot supersede itself"):
        make_clause(
            is_superseded=True,
            superseded_by="clause_001",
            superseded_at=datetime.now(timezone.utc),
        )


def test_clause_supersession_happy_path():
    c = make_clause(
        is_superseded=True,
        superseded_by="clause_999",
        superseded_at=datetime.now(timezone.utc),
    )
    assert c.superseded_by == "clause_999"


# --- Sheet -----------------------------------------------------------------


def make_sheet(**kw):
    base = dict(
        node_id="sheet_A1",
        doc_id="doc_plan_1",
        extractor_model_version="claude-vlm@2026-08",
        confidence_score=0.8,
        sheet_type=SheetType.stairs_porch,
        planset_id="SHOP4824-A6DB",
        page_number=4,
        dimensions={"stair_rise": 7.5, "tread_depth": 10.5},
    )
    return Sheet(**{**base, **kw})


def test_sheet_happy_path():
    s = make_sheet()
    assert s.dimensions["stair_rise"] == 7.5


def test_sheet_rejects_clause_prefix():
    with pytest.raises(ValidationError, match="must start with 'sheet_'"):
        make_sheet(node_id="clause_A1")


def test_sheet_rejects_nonpositive_dimension():
    with pytest.raises(ValidationError, match="must be positive"):
        make_sheet(dimensions={"stair_rise": -7.5})


# --- Document --------------------------------------------------------------


def make_doc(**kw):
    base = dict(
        doc_id="doc_001",
        doc_type=DocType.html,
        track=Track.contracts,
        source_filename="nick-ex10_1.htm",
        checksum=SHA,
        extraction_method=ExtractionMethod.html_partitioner,
    )
    return Document(**{**base, **kw})


def test_document_html_happy_path():
    d = make_doc()
    assert d.page_count is None and d.ocr_confidence is None


def test_document_the_six_stray_pdfs_are_representable():
    """The whole point of keeping track and extraction_method orthogonal: the 6
    application/pdf rows inside the MCC contracts corpus must be expressible."""
    d = make_doc(
        doc_type=DocType.pdf,
        track=Track.contracts,
        extraction_method=ExtractionMethod.vlm,
        page_count=12,
        ocr_confidence=0.93,
    )
    assert d.track is Track.contracts and d.extraction_method is ExtractionMethod.vlm


def test_document_rejects_pdf_through_html_parser():
    with pytest.raises(ValidationError, match="cannot be parsed by the HTML partitioner"):
        make_doc(doc_type=DocType.pdf)


def test_document_rejects_blueprint_without_vlm():
    with pytest.raises(ValidationError, match="must be vlm"):
        make_doc(track=Track.blueprint)


def test_document_rejects_ocr_confidence_on_html():
    with pytest.raises(ValidationError, match="ocr_confidence must be None"):
        make_doc(ocr_confidence=0.9)


def test_document_rejects_page_count_on_html():
    with pytest.raises(ValidationError, match="page_count must be None"):
        make_doc(page_count=3)


def test_document_requires_page_count_for_vlm():
    with pytest.raises(ValidationError, match="page_count is required"):
        make_doc(doc_type=DocType.pdf, extraction_method=ExtractionMethod.vlm)


def test_document_rejects_bad_checksum():
    with pytest.raises(ValidationError):
        make_doc(checksum="not-a-sha256")


# --- ReferenceEdge ---------------------------------------------------------


def make_edge(**kw):
    base = dict(
        source_node_id="clause_001",
        target_node_id="clause_002",
        reference_type=ReferenceType.amends,
        resolution_method=ResolutionMethod.exact,
        resolution_confidence=1.0,
        resolver_model_version="neo4j-exact@1",
    )
    return ReferenceEdge(**{**base, **kw})


def test_edge_happy_path():
    assert make_edge().reference_type is ReferenceType.amends


def test_edge_spans_tracks():
    """Cross-label edges are legal -- which is exactly why prefixes matter."""
    e = make_edge(target_node_id="sheet_A1", reference_type=ReferenceType.references_detail)
    assert e.target_node_id.startswith("sheet_")


def test_edge_rejects_unprefixed_endpoint():
    with pytest.raises(ValidationError, match="must be prefixed"):
        make_edge(target_node_id="002")


def test_edge_rejects_self_reference():
    with pytest.raises(ValidationError, match="cannot reference itself"):
        make_edge(target_node_id="clause_001")


def test_edge_exact_match_must_be_certain():
    with pytest.raises(ValidationError, match=r"implies confidence 1\.0"):
        make_edge(resolution_confidence=0.6)


def test_edge_fuzzy_may_be_uncertain():
    e = make_edge(resolution_method=ResolutionMethod.fuzzy, resolution_confidence=0.6)
    assert e.resolution_confidence == 0.6


# --- Correction / EvalRun --------------------------------------------------


def make_correction(**kw):
    base = dict(
        case_id="case_001",
        track=Track.contracts,
        question="Does the amendment supersede the non-compete?",
        agent_answer="No.",
        agent_citations=[Citation(node_id="clause_001", quoted_text="shall not compete")],
        corrected_answer="Yes, section 4 supersedes it.",
        corrected_citations=[Citation(node_id="clause_002", quoted_text="hereby superseded")],
        failure_category=FailureCategory.reasoning,
        reviewer_id="sirine",
        graph_snapshot_id="snap_2026_08_25",
    )
    return Correction(**{**base, **kw})


def test_correction_happy_path():
    assert make_correction().failure_category is FailureCategory.reasoning


def test_correction_rejects_approval_masquerading_as_correction():
    """Identical chosen/rejected would train the model on a null signal."""
    with pytest.raises(ValidationError, match="that is an approval"):
        make_correction(
            corrected_answer="No.",
            corrected_citations=[Citation(node_id="clause_001", quoted_text="shall not compete")],
        )


def test_correction_dpo_pair_requires_traces():
    assert make_correction().has_dpo_pair is False
    assert (
        make_correction(
            agent_reasoning_trace="looked at clause 1 only",
            corrected_reasoning_trace="checked clause 1 then followed the amends edge",
        ).has_dpo_pair
        is True
    )


def test_citation_offsets_paired():
    with pytest.raises(ValidationError, match="must be set together"):
        Citation(node_id="clause_001", quoted_text="x", char_start=5)


def test_eval_run_requires_full_git_sha():
    with pytest.raises(ValidationError):
        EvalRun(
            run_id="r1",
            task_name="clause_classification",
            model_version="m",
            dataset_version="v1",
            git_commit_sha="abc123",
        )


def test_eval_run_happy_path():
    r = EvalRun(
        run_id="r1",
        task_name="clause_classification",
        model_version="claude-opus-5",
        dataset_version="cuad@v1",
        git_commit_sha=GITSHA,
        metrics={"f1": 0.81},
    )
    assert r.adapter_version is None and r.metrics["f1"] == 0.81


# --- Cross-cutting ---------------------------------------------------------


def test_typos_are_rejected_not_ignored():
    """extra="forbid" -- the reason a dropped provenance field can't happen silently."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        make_clause(extractor_model_verison="typo")


def test_exported_json_schemas_are_current():
    """Guards against a model change landing without the exported artifact."""
    from src.schemas import PERSISTED_MODELS
    from src.schemas.export import OUT_DIR

    for model in PERSISTED_MODELS:
        name = "".join(f"_{c.lower()}" if c.isupper() else c for c in model.__name__).lstrip("_")
        path = OUT_DIR / f"{name}.schema.json"
        assert path.exists(), f"{path} missing -- run python -m src.schemas.export"
        assert (
            json.loads(path.read_text()) == model.model_json_schema()
        ), f"{path} is stale -- run python -m src.schemas.export"


# --- Real gold data --------------------------------------------------------

CUAD_TEST = Path("data/raw/cuad_v1/test.json")


@pytest.mark.skipif(not CUAD_TEST.exists(), reason="CUAD not present")
def test_clause_accepts_a_real_cuad_annotation():
    """Proves the char_start/char_end anchor fits the actual gold set -- the
    concrete payoff of dropping bbox. A bbox schema could not hold this at all.
    """
    data = json.loads(CUAD_TEST.read_text())["data"]
    for contract in data:
        for para in contract["paragraphs"]:
            for qa in para["qas"]:
                if qa.get("answers"):
                    ans = qa["answers"][0]
                    c = Clause(
                        node_id="clause_cuad_0",
                        doc_id="doc_cuad_0",
                        extractor_model_version="cuad_gold@v1",
                        confidence_score=1.0,
                        text=ans["text"],
                        char_start=ans["answer_start"],
                        char_end=ans["answer_start"] + len(ans["text"]),
                        dom_path="n/a",
                    )
                    # The offsets must actually locate the text in the source.
                    assert para["context"][c.char_start : c.char_end] == c.text
                    return
    pytest.skip("no answered questions found in CUAD test split")
