"""Extract the dates that identify a contract, and the dates it points at.

WHY THIS EXISTS
    Cross-document resolution has to answer "which document is 'the Agreement'?"
    28% of amendments answer it themselves, in their own text: "Agreement dated
    as of August 5, 2021". A date is an EXACT key -- a document either carries it
    or it does not -- so this replaces a similarity guess with a lookup.

TWO DIFFERENT DATES, AND THEY ARE NOT INTERCHANGEABLE
    effective date : when the contract starts applying. Stated in its own text
                     ("entered into as of February 3, 2025").
    filing date    : when it reached the SEC. That is `date_filed` in the MCC
                     metadata.

    They differ, often by weeks. An amendment names the base agreement's
    EFFECTIVE date, so matching a reference against filing dates would mostly
    miss. Both extractors below exist for that reason.
"""

from __future__ import annotations

import re
from datetime import date

MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ],
        start=1,
    )
}
MONTH_ALT = "|".join(MONTHS)

# "August 5, 2021", "August 5 2021", "5 August 2021"
_LONG = rf"(?:(?P<mon>{MONTH_ALT})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>\d{{4}}))"
_NUMERIC = r"(?:(?P<m2>\d{1,2})/(?P<d2>\d{1,2})/(?P<y2>\d{2,4}))"
DATE_PAT = f"(?:{_LONG}|{_NUMERIC})"

# THIS document's own date, and only its own.
#
# The SELF-REFERENCE prefix ("This Agreement", "This Second Amendment ...") is
# what makes it its own. Without it, a looser pattern matched the date of any
# agreement mentioned nearby -- validated against filing dates, 135 of 496
# extracted dates (27%) landed more than two years before the document was
# filed, because they belonged to the agreement being amended, not to the
# amendment. One case read "amends the Employment Agreement ... dated
# October 16, 2019" and was extracted as the 2024 filing's own date.
#
# A contract opens by naming itself: "This Amendment to Employment Agreement
# (this "Amendment") is entered into as of June 13, 2025".
EFFECTIVE_RE = re.compile(
    r"\bThis\s+(?:[A-Z][A-Za-z]*\s+){0,5}"
    r"(?:Agreement|Amendment|Plan|Contract|Release|Award)\b"
    r"[^.;]{0,200}?"
    r"(?:entered\s+into|made|executed|dated|effective)"
    r"(?:\s+and\s+(?:made|effective|entered\s+into))?"
    rf"\s+(?:as\s+of\s+|on\s+|this\s+)?{DATE_PAT}",
    re.I,
)

# A date belonging to ANOTHER agreement this document refers to.
# "the Employment Agreement dated October 16, 2019", "Agreement, dated as of ..."
REFERENCED_RE = re.compile(
    r"(?:Agreement|Plan|Contract)\b[^.;]{0,90}?" rf"\bdated\s+(?:as\s+of\s+)?{DATE_PAT}",
    re.I,
)


# Plans and award agreements do not open with "This Agreement is entered into".
# They carry their date as a restatement or amendment stamp in the title block:
#   "2016 Associate Stock Purchase Plan (As amended effective February 1, 2024)"
#   "EXECUTIVE SEVERANCE POLICY Amended and Restated Effective as of January 4, 2023"
#   "Compensation Plan for Non-Employee Directors Restatement Date As of January 1, 2024"
# For a plan, the amendment/restatement date IS its own effective date, so these
# are legitimate -- they are a second FORM of the same fact, not a second fact.
PLAN_EFFECTIVE_RE = re.compile(
    r"(?:(?:as\s+)?amended|amended\s+and\s+restated|restatement\s+date|restated)\s+"
    r"(?:and\s+restated\s+)?(?:effective\s+)?(?:as\s+of\s+|on\s+)?"
    rf"{DATE_PAT}",
    re.I,
)


def _to_date(m: re.Match) -> date | None:
    """Build a date from whichever branch of the pattern matched."""
    try:
        if m.group("mon"):
            return date(int(m.group("year")), MONTHS[m.group("mon").lower()], int(m.group("day")))
        year = int(m.group("y2"))
        if year < 100:  # two-digit year: 99 -> 1999, 24 -> 2024
            year += 1900 if year > 50 else 2000
        return date(year, int(m.group("m2")), int(m.group("d2")))
    except (ValueError, TypeError):
        # Guards real garbage like "February 31" and "13/45/2020". A bad date is
        # dropped rather than raised: one malformed contract must not stop a
        # 28,817-document run.
        return None


def effective_date(
    text: str, search_chars: int = 4000, include_plan_form: bool = False
) -> date | None:
    """This document's own effective date, or None.

    Only the opening is searched. A contract states its own date in the first
    paragraph; later mentions of "effective as of" refer to other things
    (vesting dates, notice periods), and taking those would be wrong.

    TWO FORMS, WITH DIFFERENT PRECISION -- measured against filing dates over
    1000 documents, since a real effective date sits within days of its filing:

      self-reference only (default)   27% recall, median 6 days, 15% implausible
      + plan/restatement stamp        27%->27% recall... in fact 18%->27% recall,
                                      but median 6->42 days and 15%->22% implausible

    So the plan form is measurably noisier. It is OFF by default: this date is a
    join key for creating cross-document links, and a wrong key produces a
    confidently wrong edge -- the failure mode this project keeps running into.
    Coverage reporting, which only counts what is findable, can opt in.
    """
    window = text[:search_chars]
    m = EFFECTIVE_RE.search(window)
    if not m and include_plan_form:
        # The plan/award form, and only in the title block: a restatement stamp
        # belongs at the top, while "as amended" deep in the body usually refers
        # to some OTHER instrument.
        m = PLAN_EFFECTIVE_RE.search(window[:1500])
    if not m:
        return None
    # If the same span is also claimed by the referenced-agreement pattern, it
    # belongs to another contract. Drop it rather than report it as ours.
    for other in REFERENCED_RE.finditer(window):
        if other.start() <= m.start() < other.end():
            return None
    return _to_date(m)


def referenced_dates(text: str, search_chars: int = 8000) -> list[date]:
    """Dates of OTHER agreements this document points at, in order of appearance.

    A wider window than effective_date: an amendment may name its target several
    paragraphs in. Duplicates are collapsed, order preserved -- the first
    mention is usually the document being amended.
    """
    out: list[date] = []
    for m in REFERENCED_RE.finditer(text[:search_chars]):
        d = _to_date(m)
        if d and d not in out:
            out.append(d)
    return out
