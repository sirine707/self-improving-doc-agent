"""Tests for exact reference resolution.

Each case here came from reading real resolver output and finding it wrong.
"""

from __future__ import annotations

import pytest

from src.ingestion.resolve import (
    classify_reference_type,
    find_mentions,
    resolve_document,
    section_index,
)
from src.schemas import Clause, ReferenceType


def clause(idx: int, text: str, **kw) -> Clause:
    base = dict(
        node_id=f"clause_T_{idx:03d}",
        doc_id="T",
        text=text,
        char_start=idx * 1000,
        char_end=idx * 1000 + len(text),
        dom_path=f"body>p:nth-of-type({idx + 1})",
        extractor_model_version="test@1",
        confidence_score=1.0,
    )
    return Clause(**{**base, **kw})


# --- finding mentions ------------------------------------------------------


def test_finds_section_number_as_the_join_key():
    """Heading text varies ("12 Notices", "Section 12 (NOTICE)") but the number
    is stable, so the number is what resolution matches on."""
    m = find_mentions("as provided in Section 12 hereof")[0]
    assert m.number == "12"


@pytest.mark.parametrize(
    "text,number",
    [("Section 5(e) is amended", "5"), ("Article IV applies", "IV"), ("Clause 2.1 states", "2.1")],
)
def test_finds_various_reference_forms(text, number):
    assert find_mentions(text)[0].number == number


def test_this_section_is_scoped_to_the_same_document():
    assert find_mentions("notwithstanding anything in this Section 13")[0].intra_document is True


def test_of_the_agreement_is_scoped_outside_the_document():
    """ "the Agreement" names no document, so there is nothing exact to match --
    this is the case the fuzzy half exists for."""
    m = find_mentions("Section 12 of the Agreement is hereby amended")[0]
    assert m.intra_document is False


def test_bare_reference_defaults_to_this_document():
    assert find_mentions("as set out in Section 4")[0].intra_document is True


# --- typing the edge -------------------------------------------------------


def test_supersession_language_is_detected():
    assert (
        classify_reference_type("Section 5 is hereby deleted in its entirety and replaced")
        is ReferenceType.supersedes
    )


def test_plain_citation_is_cites():
    assert classify_reference_type("as provided in Section 12 hereof") is ReferenceType.cites


def test_a_plan_name_containing_amended_and_restated_is_not_supersession():
    """The bug this guards: a title page reading "Amended and Restated Fiscal
    2002 Share Incentive Plan" typed every reference in it as supersedes,
    because the type was read from the whole clause. "Amended and Restated"
    there is part of the plan's NAME. Type is now read from a window around the
    mention -- so a mention far from that phrase is unaffected.
    """
    long_clause = (
        "Restricted Stock Unit Award Agreement Under The Amended and Restated Fiscal "
        + ("filler text " * 40)
        + "as further described in Section 7 of this award."
    )
    mentions = find_mentions(long_clause)
    assert len(mentions) == 1
    assert classify_reference_type(mentions[0].window) is ReferenceType.cites


# --- indexing sections -----------------------------------------------------


@pytest.mark.parametrize(
    "text,key",
    [
        ("Section 2 (“TERM”) . Effective as of the date", "2"),
        ("2. Salary . Paid monthly.", "2"),
        ("ARTICLE IV - Termination", "IV"),
        ("12. NOTICES", "12"),
    ],
)
def test_section_openers_are_indexed(text, key):
    assert section_index([clause(0, text)]) == {key: "clause_T_000"}


@pytest.mark.parametrize(
    "text",
    [
        "33. objectives at targeted levels during the balance of a Performance Period",
        "4. to utilize a particular method of payment. The exercise price",
        "1650 Farnam Street",
        "100% of base salary shall be paid",
        "Page | 3 with the applicable tax laws",
    ],
)
def test_list_items_and_numbers_are_not_indexed_as_sections(text):
    """A loose pattern indexed these as sections, and 98% of resulting edges
    pointed at list-item text. A wrong index entry is worse than a missing one:
    it produces a confidently wrong edge."""
    assert section_index([clause(0, text)]) == {}


def test_keyword_opener_wins_over_a_numbered_heading():
    """Both forms can claim the same number; the explicit keyword is stronger."""
    idx = section_index(
        [clause(0, "9. Notices . Sent by mail."), clause(1, "Section 9 (NOTICES) .")]
    )
    assert idx["9"] == "clause_T_001"


# --- resolving a document --------------------------------------------------


def test_reference_becomes_an_edge():
    clauses = [
        clause(0, "Section 4 (“TERMINATION”) . The Company may terminate."),
        clause(1, "Severance is calculated as described in Section 4 above."),
    ]
    edges, stats = resolve_document(clauses)
    assert len(edges) == 1
    assert edges[0].source_node_id == "clause_T_001"
    assert edges[0].target_node_id == "clause_T_000"
    assert edges[0].resolution_confidence == 1.0
    assert stats.resolved == 1


def test_self_reference_is_skipped_not_written():
    """ "notwithstanding anything in this Section 13" written INSIDE Section 13.
    Common, and an edge from a node to itself carries no information (the schema
    forbids it outright)."""
    clauses = [
        clause(0, "Section 13 (“REMEDIES”) . Notwithstanding this Section 13, remedies apply.")
    ]
    edges, stats = resolve_document(clauses)
    assert edges == []
    # TWO mentions, both self-references: the section's own opening
    # "Section 13 (REMEDIES)" is itself matched by the reference regex, then
    # "this Section 13" in the body. Counting the opener inflates
    # mentions_found slightly, but it is harmless -- both are skipped, and a
    # heading referring to itself can never produce an edge.
    assert stats.mentions == 2
    assert stats.self_reference == 2


def test_cross_document_reference_is_counted_not_guessed():
    clauses = [clause(0, "Section 12 of the Agreement is hereby amended and revised.")]
    edges, stats = resolve_document(clauses)
    assert edges == []
    assert stats.cross_document == 1


def test_repeated_reference_produces_one_edge():
    clauses = [
        clause(0, "Section 4 (“TERM”) . One year."),
        clause(1, "Per Section 4, and also under Section 4, and again Section 4."),
    ]
    edges, _ = resolve_document(clauses)
    assert len(edges) == 1
