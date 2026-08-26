"""Tests for date extraction.

The distinction these pin down: a document's OWN effective date versus the date
of another agreement it refers to. Conflating them was a real bug -- validated
against filing dates, 27% of extracted "effective dates" landed more than two
years before the document was filed because they belonged to the agreement being
amended.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.ingestion.dates import effective_date, referenced_dates


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "This Employment Agreement (this “Agreement”) is entered into as of "
            "February 3, 2025, by and between Aware, Inc.",
            date(2025, 2, 3),
        ),
        ("This Agreement is made and effective as of June 19, 2024", date(2024, 6, 19)),
        (
            "This Second Amendment to Employment Agreement is entered into as of June 13, 2025",
            date(2025, 6, 13),
        ),
        ("This Agreement is dated as of 3/15/2020 between the parties", date(2020, 3, 15)),
    ],
)
def test_extracts_the_documents_own_date(text, expected):
    assert effective_date(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "amends the Employment Agreement between Company and Executive dated October 16, 2019",
        "the Agreement dated as of August 5, 2021 is hereby amended",
        "the agreement dated March 22, 2010 shall be superseded",
    ],
)
def test_another_agreements_date_is_not_taken_as_our_own(text):
    """The self-reference prefix ("This ... Agreement") is what makes a date the
    document's own. Without it these were extracted as the filing's date."""
    assert effective_date(text) is None


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "amends the Employment Agreement between Company and Executive dated October 16, 2019",
            [date(2019, 10, 16)],
        ),
        ("the Agreement dated as of August 5, 2021 is hereby amended", [date(2021, 8, 5)]),
    ],
)
def test_extracts_referenced_agreement_dates(text, expected):
    assert referenced_dates(text) == expected


def test_referenced_dates_are_deduplicated_in_order():
    text = (
        "the Agreement dated January 1, 2020 and the Plan dated June 5, 2021, "
        "and again the Agreement dated January 1, 2020"
    )
    assert referenced_dates(text) == [date(2020, 1, 1), date(2021, 6, 5)]


def test_plan_restatement_form_is_off_by_default():
    """Measured noisier than the self-reference form (median distance to filing
    6d -> 42d, implausible 16% -> 22%), so creating links must opt in
    deliberately -- a wrong join key makes a confidently wrong edge."""
    text = "EXECUTIVE SEVERANCE POLICY Amended and Restated Effective as of January 4, 2023"
    assert effective_date(text) is None
    assert effective_date(text, include_plan_form=True) == date(2023, 1, 4)


def test_impossible_dates_are_dropped_not_raised():
    """One malformed contract must not stop a 28,817-document run."""
    assert effective_date("This Agreement is dated as of February 31, 2024") is None
    assert referenced_dates("the Agreement dated 13/45/2020") == []


def test_two_digit_years_are_windowed():
    assert effective_date("This Agreement is dated as of 1/5/99") == date(1999, 1, 5)
    assert effective_date("This Agreement is dated as of 1/5/24") == date(2024, 1, 5)
