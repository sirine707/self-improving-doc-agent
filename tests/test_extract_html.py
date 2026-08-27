"""Tests for Track A extraction.

Each test pins a behaviour that was found by looking at real SEC files, so a
future refactor cannot silently reintroduce a bug we already paid for.
"""

from __future__ import annotations

import pytest
from bs4 import BeautifulSoup

from src.ingestion.extract_html import (
    DOCUMENTS_DIR,
    EXTRACTOR_VERSION,
    already_extracted,
    doc_id_for,
    extract,
    extract_heading,
    flatten_line_breaks,
    is_label,
    is_noise,
    iter_leaf_blocks,
    merge_labels,
    normalize,
    split_block_text,
    strip_sec_wrapper,
    to_json,
)

# Mirrors the real shape: SEC wrapper, a div containing a nested p (the
# duplication trap), a page-number artifact, and a numbered section heading.
SAMPLE = """<DOCUMENT>
<TYPE>EX-10.1
<SEQUENCE>2
<FILENAME>test-ex10_1.htm
<TEXT>
<html><head><title>EX-10.1</title></head><body>
  <p>EMPLOYMENT AGREEMENT</p>
  <div><p>This Agreement is made as of January 1, 2026 between the parties.</p></div>
  <p>4. Governing Law . This Agreement shall be governed by Delaware law.</p>
  <div>1</div>
  <p>&nbsp;</p>
</body></html>
"""


def test_strip_sec_wrapper_removes_filing_headers():
    """Left in, the wrapper becomes a phantom clause of filing metadata."""
    out = strip_sec_wrapper(SAMPLE)
    assert out.lstrip().lower().startswith("<html")
    assert "<SEQUENCE>" not in out
    assert "EX-10.1" in SAMPLE  # was present before stripping


def test_leaf_blocks_do_not_duplicate_nested_text():
    """THE regression test. SEC contracts nest <p> inside <div>; find_all returns
    both, so the same sentence would be emitted twice."""
    soup = BeautifulSoup(strip_sec_wrapper(SAMPLE), "lxml")
    texts = [normalize(el.get_text(" ", strip=True)) for el in iter_leaf_blocks(soup)]
    texts = [t for t in texts if t]
    assert len(texts) == len(set(texts)), f"duplicate blocks: {texts}"
    assert sum("January 1, 2026" in t for t in texts) == 1


# "\u2013 4 \u2013" is an en-dash page separator, escaped so ruff does not flag
# it as a confusable hyphen -- handling all three dash forms is the point.
@pytest.mark.parametrize("text", ["1", "3.", "- 4 -", "\u2013 4 \u2013", "", " "])
def test_is_noise_rejects_page_artifacts(text):
    assert is_noise(text) is True


def test_is_noise_keeps_real_text():
    assert is_noise("Employee shall not compete.") is False


@pytest.mark.parametrize(
    "text,expected",
    [
        ("15. Effectiveness . This Agreement shall be effective from", "15 Effectiveness"),
        ("SECTION 4. Termination . The Company may terminate", "SECTION 4 Termination"),
        ("ARTICLE IV", "ARTICLE IV"),
        ("RECITALS", "RECITALS"),
        ("SCHEDULE A", "SCHEDULE A"),
    ],
)
def test_extract_heading_finds_real_headings(text, expected):
    assert extract_heading(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "IRINA NASHTATIK",  # a person
        "NICHOLAS FINANCIAL, INC.",  # a company
        "EXHIBIT 10.2",  # a filing label
        "COMPANY :",  # signature block
        "SECOND AMENDED AND RESTATED EMPLOYMENT AGREEMENT",  # document title
        "TO",  # cover-page fragment
    ],
)
def test_extract_heading_rejects_lookalikes(text):
    """All six were wrongly captured by an all-caps heuristic on real files.
    section_heading backs the exact-reference index, so precision matters more
    than coverage here."""
    assert extract_heading(text) is None


def test_extract_produces_valid_records_with_resolvable_offsets(tmp_path):
    f = tmp_path / "test-ex10_1.htm"
    f.write_text(SAMPLE)
    ex = extract(f, "doc_test_1", {"label": "employment"})

    assert ex.document.doc_id == "doc_test_1"
    assert ex.document.page_count is None  # HTML has no pages
    assert ex.document.ocr_confidence is None  # no OCR ran
    assert len(ex.document.checksum) == 64
    assert ex.clauses, "no clauses extracted"

    # The offsets ARE the citation anchor; prove each one resolves.
    for c in ex.clauses:
        assert ex.canonical_text[c.char_start : c.char_end] == c.text
        assert c.node_id.startswith("clause_")
        assert c.confidence_score == 1.0  # deterministic parse, no model guess

    # The page-number div and the &nbsp; paragraph must not become clauses.
    assert all(not is_noise(c.text) for c in ex.clauses)


def test_doc_id_is_deterministic():
    """A random id would make MERGE create a duplicate document on every re-run."""
    row = {
        "cik": "1000045",
        "accession": "000095017024072439",
        "archive_name": "1000045/000095017024072439/nick-ex10_1.htm",
    }
    assert doc_id_for(row) == doc_id_for(row)
    assert doc_id_for(row) == "1000045_000095017024072439_nick-ex10_1"


REAL = DOCUMENTS_DIR / "1000045/000095017024072439/nick-ex10_1.htm"


@pytest.mark.skipif(not REAL.exists(), reason="MCC corpus not present")
def test_extract_a_real_contract():
    ex = extract(REAL, "real_1", {})
    assert len(ex.clauses) > 10
    assert all(ex.canonical_text[c.char_start : c.char_end] == c.text for c in ex.clauses)
    # No clause text repeats within one document -- the nesting bug, on real input.
    long_texts = [c.text for c in ex.clauses if len(c.text) > 80]
    assert len(long_texts) == len(set(long_texts))


# 8.4% of the corpus lays text out with <br> instead of block tags. One sampled
# file had 724 <br> against 118 <p>.
BR_SAMPLE = """<html><body>
  <p>1. Term . One year.<br/>2. Salary . Paid monthly.<br/>3. Notices . In writing.</p>
</body></html>
"""


def test_br_splits_one_block_into_several_clauses():
    """Without this, a whole contract inside a single <p> full of <br> collapsed
    into one clause averaging 11,434 characters -- an offset into which points at
    a whole section rather than a provision."""
    soup = BeautifulSoup(BR_SAMPLE, "lxml")
    flatten_line_breaks(soup)
    blocks = list(iter_leaf_blocks(soup))
    pieces = [piece for el in blocks for piece in split_block_text(el)]
    assert len(pieces) == 3, pieces
    assert pieces[0].startswith("1. Term")
    assert pieces[1].startswith("2. Salary")
    assert pieces[2].startswith("3. Notices")


def test_br_split_clauses_get_distinct_offsets(tmp_path):
    """Several clauses may share a dom_path when one block was split at <br>;
    the offsets are what keep them distinct."""
    f = tmp_path / "br.htm"
    f.write_text(BR_SAMPLE)
    ex = extract(f, "doc_br", {})
    spans = [(c.char_start, c.char_end) for c in ex.clauses]
    assert len(spans) == len(set(spans)), "two clauses share a position"
    assert len({c.node_id for c in ex.clauses}) == len(ex.clauses)
    for c in ex.clauses:
        assert ex.canonical_text[c.char_start : c.char_end] == c.text


def test_repeated_text_within_a_document_is_allowed(tmp_path):
    """Identical text at two positions is real contract content, not a parse
    bug -- observed in a severance policy stating the same condition for two
    executive tiers. Position is what makes them distinct clauses.
    """
    f = tmp_path / "rep.htm"
    f.write_text(
        "<html><body><div><p>Executive shall be paid severance equal to one year "
        "of base salary upon a qualifying termination.</p></div>"
        "<div><p>Executive shall be paid severance equal to one year "
        "of base salary upon a qualifying termination.</p></div></body></html>"
    )
    ex = extract(f, "doc_rep", {})
    texts = [c.text for c in ex.clauses]
    assert len(texts) == 2
    assert texts[0] == texts[1]
    assert ex.clauses[0].char_start != ex.clauses[1].char_start


def _pieces(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    flatten_line_breaks(soup)
    return split_block_text(soup.find("p"))


def test_br_used_as_line_wrap_is_rejoined():
    """<br> is ambiguous: sometimes a provision separator, sometimes a visual
    line wrap. Splitting blindly shattered 53% of clauses mid-sentence -- one
    provision became four fragments sharing a dom_path, each useless as a
    citation target. Join unless the previous piece ended a sentence.
    """
    out = _pieces(
        "<p>Employee covenants and agrees that in the event Employee violates any of<br/>"
        "Employee's restrictions under this Agreement, the Company shall be entitled.</p>"
    )
    assert len(out) == 1
    assert out[0].endswith("shall be entitled.")


def test_br_between_finished_sentences_still_splits():
    out = _pieces("<p>1. Term . One year.<br/>2. Salary . Paid monthly.</p>")
    assert len(out) == 2


def test_new_provision_splits_even_without_terminal_punctuation():
    """A lettered or numbered marker opens a provision, so it splits even when
    the preceding line did not end in punctuation."""
    out = _pieces("<p>(a) First point continues here<br/>(b) Second point here</p>")
    assert len(out) == 2
    assert out[0].startswith("(a)")
    assert out[1].startswith("(b)")


def test_underlong_documents_stay_split(tmp_path):
    """Regression guard in the other direction: the rejoin must not undo the
    <br> fix and collapse a <br>-laid-out document back into one clause."""
    body = "<br/>".join(f"{i}. Provision {i} . Text for provision {i}." for i in range(1, 21))
    f = tmp_path / "brdoc.htm"
    f.write_text(f"<html><body><p>{body}</p></body></html>")
    ex = extract(f, "doc_many_br", {})
    assert len(ex.clauses) == 20


# --- label merging --------------------------------------------------------


@pytest.mark.parametrize("text", ["(a)", "(iv)", "3.", "B", "By:", "Title:", "Name:", "Date:"])
def test_is_label_recognises_markers_and_field_names(text):
    assert is_label(text) is True


@pytest.mark.parametrize(
    "text",
    ["Employee shall not compete.", "RECITALS", "Governing Law", "[***]"],
)
def test_is_label_leaves_real_content_alone(text):
    """RECITALS is a heading and [***] is a redaction marker -- both carry
    meaning and must not be swallowed into the next clause."""
    assert is_label(text) is False


class _FakeTag:
    """merge_labels only carries the element through; it never inspects it."""

    def __init__(self, name: str) -> None:
        self.name = name


def test_marker_is_attached_to_the_text_it_labels():
    """'(a)' alone is a 3-character clause: an agent citing it points at nothing,
    and the classifier is asked which of 41 categories '(a)' is."""
    a, b = _FakeTag("td2"), _FakeTag("td3")
    out = merge_labels([(a, "(a)"), (b, "Accounting for Profits . Employee covenants.")])
    assert len(out) == 1
    assert out[0][1] == "(a) Accounting for Profits . Employee covenants."
    # dom_path comes from the label's element -- offsets start there.
    assert out[0][0] is a


def test_consecutive_labels_collapse_together():
    tags = [_FakeTag(f"t{i}") for i in range(3)]
    out = merge_labels([(tags[0], "By:"), (tags[1], "Name:"), (tags[2], "Michael McCleary")])
    assert len(out) == 1
    assert out[0][1] == "By: Name: Michael McCleary"


def test_trailing_label_with_no_content_is_dropped():
    """A dangling 'By:' at a document's end carries no provision."""
    out = merge_labels([(_FakeTag("p"), "Real clause text here."), (_FakeTag("p"), "By:")])
    assert len(out) == 1
    assert out[0][1] == "Real clause text here."


def test_signature_blanks_are_noise():
    assert is_noise("______________________") is True
    assert is_noise("____ ____") is True


def test_marker_in_a_separate_table_cell_is_merged_end_to_end(tmp_path):
    """The real shape: marker in td:nth-of-type(2), provision in
    td:nth-of-type(3). No within-block split can join those."""
    f = tmp_path / "cells.htm"
    f.write_text(
        "<html><body><table><tr>"
        "<td>(a)</td>"
        "<td><p>Accounting for Profits . Employee covenants and agrees.</p></td>"
        "</tr></table></body></html>"
    )
    ex = extract(f, "doc_cells", {})
    assert len(ex.clauses) == 1
    assert ex.clauses[0].text.startswith("(a) Accounting for Profits")
    assert (
        ex.canonical_text[ex.clauses[0].char_start : ex.clauses[0].char_end] == ex.clauses[0].text
    )


# --- resume / skip --------------------------------------------------------


def _write_output(tmp_path, source, doc_id="doc_skip"):
    """Extract source and persist the JSON, as a real run would."""
    import json

    ex = extract(source, doc_id, {})
    out = tmp_path / f"{doc_id}.json"
    out.write_text(json.dumps(to_json(ex), indent=2))
    return out


def test_valid_output_is_skipped(tmp_path):
    """The whole point: a second run over unchanged files does no parsing.
    Measured on the real corpus, 8 minutes became 16 seconds."""
    src = tmp_path / "a.htm"
    src.write_text(SAMPLE)
    out = _write_output(tmp_path, src)
    assert already_extracted(out, src) is True


def test_missing_output_is_not_skipped(tmp_path):
    src = tmp_path / "a.htm"
    src.write_text(SAMPLE)
    assert already_extracted(tmp_path / "nope.json", src) is False


def test_changed_source_is_detected(tmp_path):
    """Content, not timestamps: re-downloading a file changes its mtime without
    changing a byte, and touch changes it deliberately."""
    src = tmp_path / "a.htm"
    src.write_text(SAMPLE)
    out = _write_output(tmp_path, src)
    src.write_text(SAMPLE.replace("Delaware law", "New York law"))
    assert already_extracted(out, src) is False


def test_stale_extractor_version_is_detected(tmp_path):
    """Output from an older extractor is stale even when the source is
    untouched -- that is the mixed-version directory that makes debugging
    miserable."""
    import json

    src = tmp_path / "a.htm"
    src.write_text(SAMPLE)
    out = _write_output(tmp_path, src)
    payload = json.loads(out.read_text())
    for c in payload["clauses"]:
        c["extractor_model_version"] = "extract_html@0.0.1"
    out.write_text(json.dumps(payload))
    assert already_extracted(out, src) is False
    assert EXTRACTOR_VERSION != "extract_html@0.0.1"


def test_truncated_output_is_not_trusted(tmp_path):
    """A run killed mid-write leaves invalid JSON. Re-extract rather than crash."""
    src = tmp_path / "a.htm"
    src.write_text(SAMPLE)
    out = tmp_path / "half.json"
    out.write_text('{"document": {"checksum": "abc"')
    assert already_extracted(out, src) is False
