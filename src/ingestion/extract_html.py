"""Track A extraction: SEC .htm contracts -> validated Document + Clause objects.

WHY THIS IS NOT A VLM (guide §6)
    These files are machine-readable HTML with real markup. A vision model would
    be slower, cost money per page, and be *less* accurate than reading the tags
    directly. The VLM is reserved for Track B, where the source is a drawing.

WHY BeautifulSoup RATHER THAN Unstructured.io
    The guide offers either. Our Clause schema requires `char_start`/`char_end`
    offsets and a `dom_path` -- Unstructured returns text elements without
    character offsets into a canonical document text, so those fields could not
    be populated from its output. We need the offsets because they are the
    citation anchor AND the format CUAD's gold annotations use.

WHAT THE OFFSETS ARE RELATIVE TO
    A canonical plain-text rendering of the document, produced here and stored
    alongside the clauses. Not the raw HTML -- byte offsets into markup would
    shift if the file were reformatted, and could not be compared to CUAD.

Run:
    python -m src.ingestion.extract_html --limit 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import logging.config
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from bs4 import BeautifulSoup, Tag

from config.settings import settings
from src.schemas import (
    Clause,
    DocType,
    Document,
    ExtractionMethod,
    Track,
)

# Bumped whenever parsing logic changes, and stamped onto every node it
# produces. This is what makes a bad extraction traceable to its cause later.
EXTRACTOR_VERSION = "extract_html@0.4.0"  # 0.4.0: merge list markers/labels

MCC_ROOT = settings.raw_dir / "mcc_slice"
METADATA_CSV = MCC_ROOT / "metadata.csv"
DOCUMENTS_DIR = MCC_ROOT / "documents"

# Tags that hold a paragraph's worth of text. Only LEAF instances are used --
# see iter_leaf_blocks for why.
BLOCK_TAGS = ("p", "div", "td", "li", "h1", "h2", "h3", "h4")

# Heading detection, tuned for PRECISION over coverage.
#
# A first attempt treated any short ALL-CAPS block as a heading. Measured on 10
# real contracts that produced 24 of 30 distinct "headings" from that rule alone,
# and they were mostly junk: people's names (IRINA NASHTATIK), company names
# (NICHOLAS FINANCIAL, INC.), exhibit labels (EXHIBIT 10.2) and signature-block
# fragments (COMPANY :). section_heading backs the exact-reference lookup index
# in Neo4j, so a sparse-but-correct field beats a fully-populated wrong one --
# a junk index returns confident nonsense.
#
# Deriving deeper semantic structure is the LLM clause classifier's job (guide
# §6: "the genuinely learned step"), not a regex's.

# "15. Effectiveness .", "SECTION 4. Termination .", "ARTICLE IV. Term ."
# Captures only the TITLE, not the clause body that follows it -- the earlier
# version returned the whole 150-char block as its own heading.
SECTION_TITLE_RE = re.compile(
    r"^\s*(?:(?:ARTICLE|SECTION)\s+[\dIVXLC]+|\d{1,2})[.:)]?\s+" r"([A-Z][^.]{2,60}?)\s*\.\s",
)

# Bare "ARTICLE V" / "SECTION 7" on its own line, with no title.
SECTION_NUMBER_ONLY_RE = re.compile(r"^\s*(ARTICLE|SECTION)\s+([\dIVXLC]+)\s*[.:]?\s*$", re.I)

# The only all-caps blocks that are genuinely structural dividers. An explicit
# allowlist rather than a shape heuristic, because "all caps" describes names
# and titles just as well as it describes headings.
STRUCTURAL_DIVIDERS = frozenset(
    {"RECITALS", "WITNESSETH", "AGREEMENTS", "AGREEMENT", "DEFINITIONS", "BACKGROUND"}
)
DIVIDER_PREFIX_RE = re.compile(r"^(SCHEDULE|EXHIBIT|ANNEX|APPENDIX)\s+[A-Z0-9]{1,4}$")

log = logging.getLogger("src.ingestion.extract_html")


# --- helpers ---------------------------------------------------------------


def setup_logging() -> None:
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "logging.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    logging.config.dictConfig(cfg)


def strip_sec_wrapper(raw: str) -> str:
    """SEC filings wrap the real HTML in <DOCUMENT><TYPE>...<TEXT> headers.

    Verified on 300/300 sampled files, so this is the shape, not a special case.
    Feeding the wrapper to a parser produces a phantom first block containing
    "EX-10.1 2 nick-ex10_1.htm" -- filing metadata masquerading as contract text.
    """
    idx = raw.lower().find("<html")
    return raw[idx:] if idx != -1 else raw


def normalize(text: str) -> str:
    """Collapse whitespace. SEC HTML is full of newlines and non-breaking spaces
    used for visual layout; they carry no meaning and would corrupt offsets."""
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def dom_path(el: Tag) -> str:
    """A stable address for an element, e.g. body>div:nth-of-type(3)>p:nth-of-type(2).

    Lets a reviewer jump from a citation back to the exact spot in the source
    file, which a character offset alone does not give you.
    """
    parts = []
    node = el
    while isinstance(node, Tag) and node.name not in ("html", "[document]"):
        siblings = node.parent.find_all(node.name, recursive=False) if node.parent else []
        if len(siblings) > 1:
            parts.append(f"{node.name}:nth-of-type({siblings.index(node) + 1})")
        else:
            parts.append(node.name)
        node = node.parent
    return ">".join(reversed(parts))


def iter_leaf_blocks(soup: BeautifulSoup):
    """Yield only block elements that contain no nested block element.

    THE BUG THIS AVOIDS: SEC contracts nest <p> inside <div>. find_all returns
    both, so the same sentence is emitted twice -- once from the div, once from
    the p. Observed directly in nick-ex10_1.htm, where "Section 2 (TERM)..."
    appeared as both a div and its child. Taking leaves only emits each span of
    text exactly once.
    """
    for el in soup.find_all(BLOCK_TAGS):
        if el.find(BLOCK_TAGS) is None:
            yield el


def is_noise(text: str) -> bool:
    """Page numbers and separator artifacts, not contract content."""
    if len(text) < 2:
        return True
    # The en dash and em dash are intentional: SEC page separators are written
    # as "- 4 -" and "\u2014 4 \u2014". noqa because ruff flags them as
    # confusable with a plain hyphen, which is exactly why all three are listed.
    if re.fullmatch(r"[\d\s\-\u2013\u2014.,;:|/()_*]+", text):
        return True
    return False


def extract_heading(text: str) -> str | None:
    """Return the section heading this block introduces, or None.

    Returns the heading TEXT rather than a bool, so a clause that both starts a
    section and contains its body gets a clean "15. Effectiveness" instead of
    being labelled with its own full paragraph.
    """
    stripped = text.strip()

    if m := SECTION_NUMBER_ONLY_RE.match(stripped):
        return f"{m.group(1).upper()} {m.group(2).upper()}"

    if m := SECTION_TITLE_RE.match(stripped):
        prefix = stripped[: m.start(1)].strip().rstrip(".:)").strip()
        return f"{prefix} {m.group(1).strip()}".strip()

    upper = stripped.rstrip(":.").strip().upper()
    if upper in STRUCTURAL_DIVIDERS or DIVIDER_PREFIX_RE.match(upper):
        return upper

    return None


# Sentinel marking a <br>. Inserted before text extraction so a block can be
# split on line breaks, then discarded by normalize().
BR_MARK = "\n"


def flatten_line_breaks(soup: BeautifulSoup) -> None:
    """Turn every <br> into a newline in the text stream.

    WHY: 8.4% of this corpus (84 of 1000 sampled documents) lays out contract
    text with <br> rather than block tags -- one file had 724 <br> against 118
    <p>. Splitting only on block elements collapsed those whole documents into a
    couple of clauses averaging 11,434 characters each, which destroys citation
    granularity: an offset into an 11k-character "clause" points at a whole
    section, not a provision.
    """
    for br in soup.find_all("br"):
        br.replace_with(BR_MARK)


# A piece that ends in terminal punctuation (optionally followed by a closing
# quote or bracket) finished a sentence. Anything else was cut mid-sentence.
SENTENCE_END_RE = re.compile(r"[.;:!?][)\"\u201d\u2019\']*$")

# A piece that starts a new provision: "3.", "(a)", "(iv)", "SECTION 4",
# "ARTICLE II". Such a piece begins a clause even if the previous line did not
# end in punctuation.
NEW_PROVISION_RE = re.compile(
    r"^(?:\d{1,2}\.\s|\([a-zA-Z0-9]{1,4}\)\s|(?:ARTICLE|SECTION)\s)",
)


def split_block_text(el: Tag) -> list[str]:
    """Text of one leaf block, split at <br> boundaries, then re-joined where
    the <br> was a line WRAP rather than a paragraph break.

    WHY THE RE-JOIN: <br> is ambiguous in this corpus. Some documents use it to
    separate provisions; others use it to wrap a single sentence for visual
    layout. Splitting on it blindly shattered 53% of clauses mid-sentence --
    four consecutive "clauses" sharing one dom_path that read
    "...in the event Employee violates any of" / "Employee's restrictions or
    obligations under this Agreement, the Company shall be entitled..." -- one
    provision cut into fragments, each useless as a citation target.

    Note this was INVISIBLE in the chars-per-clause metric, which improved as
    quality collapsed: the metric rewarded splitting. It only showed up on
    reading actual consecutive clauses.

    Rule: join a piece onto the previous one unless the previous piece ended a
    sentence, or this piece opens a new numbered/lettered provision.

    Splitting happens BEFORE normalize(), because normalize collapses all
    whitespace and would erase the line breaks being split on.
    """
    raw = el.get_text(" ", strip=False)
    pieces = [piece for piece in (normalize(p) for p in raw.split(BR_MARK)) if piece]

    merged: list[str] = []
    for piece in pieces:
        continues_previous = (
            merged and not SENTENCE_END_RE.search(merged[-1]) and not NEW_PROVISION_RE.match(piece)
        )
        if continues_previous:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return merged


# A "label" is a fragment that introduces the text after it rather than saying
# anything itself: a list marker, or a signature-block field name. Measured on
# 1000 documents, these were ~10% of all clauses -- 431 'By:', 290 '(a)',
# 258 'Title:' -- each stored as its own clause.
LABEL_RE = re.compile(r"^\(?[a-zA-Z0-9]{1,4}\)?[.:]?$")
FIELD_LABELS = frozenset(
    {"by:", "name:", "title:", "date:", "dated:", "from:", "to:", "re:", "attest:"}
)
MAX_LABEL_LEN = 14


def is_label(text: str) -> bool:
    """True for '(a)', '(iv)', '3.', 'By:', 'Title:' -- fragments that label the
    following text instead of carrying content of their own."""
    if len(text) > MAX_LABEL_LEN:
        return False
    return bool(LABEL_RE.match(text)) or text.lower() in FIELD_LABELS


def merge_labels(pieces: list[tuple[Tag, str]]) -> list[tuple[Tag, str]]:
    """Attach each label to the piece that follows it.

    WHY THIS IS A SEPARATE PASS: markers and their content sit in DIFFERENT html
    elements -- typically adjacent table cells, td:nth-of-type(2) holding '(a)'
    and td:nth-of-type(3) holding the provision. Splitting a single block cannot
    join them, so the merge has to run over the flattened sequence.

    WHAT IT FIXES: '(a)' stored alone is a 3-character clause. An agent citing it
    points at nothing, and the clause classifier is asked which of 41 categories
    '(a)' belongs to. Merged, the clause reads
    '(a) Accounting for Profits . Employee covenants...' -- a citable provision
    that keeps its identifier.

    Consecutive labels collapse together ('By:' then 'Name:' then a value), and a
    trailing label with nothing after it is dropped rather than kept as a stub.
    """
    merged: list[tuple[Tag, str]] = []
    pending: list[str] = []
    pending_el: Tag | None = None

    for el, text in pieces:
        if is_label(text):
            if pending_el is None:
                pending_el = el
            pending.append(text)
            continue
        if pending:
            # dom_path comes from the label's element: it is where the clause
            # starts, and offsets are measured from there.
            merged.append((pending_el, " ".join([*pending, text])))
            pending, pending_el = [], None
        else:
            merged.append((el, text))

    # Labels with no following content (a dangling 'By:' at a document's end)
    # are dropped: a clause consisting only of a label carries no provision.
    return merged


@dataclass
class Extraction:
    document: Document
    clauses: list[Clause]
    canonical_text: str
    source_metadata: dict


# --- the extractor ---------------------------------------------------------


def extract(path: Path, doc_id: str, source_metadata: dict) -> Extraction:
    raw_bytes = path.read_bytes()
    checksum = hashlib.sha256(raw_bytes).hexdigest()
    soup = BeautifulSoup(strip_sec_wrapper(raw_bytes.decode("utf-8", "replace")), "lxml")
    flatten_line_breaks(soup)

    document = Document(
        doc_id=doc_id,
        doc_type=DocType.html,
        track=Track.contracts,
        source_filename=path.name,
        checksum=checksum,
        extraction_method=ExtractionMethod.html_partitioner,
        # page_count / ocr_confidence stay None: HTML has neither.
    )

    # PASS 1 -- collect every text piece with the element it came from.
    # Offsets are assigned only after merging, because merging changes them.
    raw_pieces: list[tuple[Tag, str]] = [
        (el, text)
        for el in iter_leaf_blocks(soup)
        for text in split_block_text(el)
        if not is_noise(text)
    ]

    # PASS 2 -- attach list markers and field labels to the text they introduce.
    raw_pieces = merge_labels(raw_pieces)

    # PASS 3 -- assign offsets and build the validated clauses.
    clauses: list[Clause] = []
    pieces: list[str] = []
    cursor = 0
    current_heading: str | None = None
    separator = "\n\n"

    for el, text in raw_pieces:
        if heading := extract_heading(text):
            current_heading = heading

        start = cursor
        end = start + len(text)
        pieces.append(text)
        cursor = end + len(separator)

        clauses.append(
            Clause(
                node_id=f"clause_{doc_id}_{len(clauses):04d}",
                doc_id=doc_id,
                text=text,
                char_start=start,
                char_end=end,
                # Several clauses can share a dom_path when one block was split
                # at <br>; the char offsets keep them distinct.
                dom_path=dom_path(el),
                section_heading=current_heading,
                # Deterministic parsing: no model uncertainty to report.
                # A VLM extraction would carry a real score here.
                confidence_score=1.0,
                extractor_model_version=EXTRACTOR_VERSION,
            )
        )

    canonical_text = separator.join(pieces)

    # The offsets are the citation anchor, so prove they resolve rather than
    # trusting the arithmetic above.
    for c in clauses:
        located = canonical_text[c.char_start : c.char_end]
        if located != c.text:
            raise AssertionError(
                f"offset drift in {doc_id} at {c.node_id}: "
                f"expected {c.text[:40]!r}, canonical text has {located[:40]!r}"
            )

    return Extraction(document, clauses, canonical_text, source_metadata)


def to_json(ex: Extraction) -> dict:
    return {
        "document": ex.document.model_dump(mode="json"),
        "clauses": [c.model_dump(mode="json") for c in ex.clauses],
        "canonical_text": ex.canonical_text,
        # Kept beside the Document rather than inside it: these are MCC catalogue
        # fields, not properties of the document itself, and Document forbids
        # extra fields. The amend/restate flags are the raw material for the
        # reference-resolution gold set (guide §7).
        "source_metadata": ex.source_metadata,
    }


# --- batch driver ----------------------------------------------------------


def already_extracted(out_path: Path, source: Path) -> bool:
    """True when out_path holds valid output for source, byte-for-byte.

    Document.checksum has existed since the schemas were written, for exactly
    this purpose, but nothing read it back -- so every run re-parsed everything.
    Harmless at 8 free minutes; not harmless for the LLM clause classifier over
    3.48M clauses, where a crash at 90% would mean paying for the whole run again.

    Compares CONTENT, not timestamps: re-downloading a file changes its
    modification time without changing a byte, and `touch` changes it
    deliberately. Only a checksum answers "are these the same bytes?".

    The extractor version is checked too. Output written by 0.3.0 is stale even
    though the source is unchanged -- that is precisely the mixed-version
    directory that makes debugging miserable.
    """
    if not out_path.exists():
        return False
    try:
        payload = json.loads(out_path.read_text())
        recorded = payload["document"]["checksum"]
        version = payload["clauses"][0]["extractor_model_version"] if payload["clauses"] else None
    except (json.JSONDecodeError, KeyError, IndexError):
        return False  # truncated or older shape -> re-extract
    if version != EXTRACTOR_VERSION:
        return False
    return recorded == hashlib.sha256(source.read_bytes()).hexdigest()


def load_metadata() -> list[dict]:
    import csv

    with open(METADATA_CSV, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def doc_id_for(row: dict) -> str:
    """Stable id from the filing's own coordinates: CIK + accession + filename.

    Not a random uuid -- re-running extraction must produce the same doc_id, or
    the MERGE in graph_repo would create a second copy of every document.
    """
    stem = Path(row["archive_name"]).stem
    return f"{row['cik']}_{row['accession']}_{stem}"


def run(limit: int, out_dir: Path, force: bool = False) -> dict:
    rows = load_metadata()
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "extracted": 0,
        "skipped": 0,
        "clauses": 0,
        "routed_to_vlm": 0,
        "missing": 0,
        "failed": 0,
    }

    for row in rows:
        if stats["extracted"] >= limit:
            break

        # THE ROUTING DECISION (guide §6). 6 of 28,823 rows are application/pdf.
        # They are logged and skipped here, not silently dropped -- a dropped
        # document you never hear about is indistinguishable from one that
        # parsed correctly.
        if row["content_type"] == "application/pdf":
            stats["routed_to_vlm"] += 1
            log.info(
                "routing to VLM path, not the HTML parser",
                extra={
                    "archive_name": row["archive_name"],
                    "content_type": row["content_type"],
                    "target": "src/ingestion/extract_blueprint.py",
                    "status": "deferred - extract_blueprint.py not implemented yet",
                },
            )
            continue

        path = DOCUMENTS_DIR / row["archive_name"]
        if not path.exists():
            stats["missing"] += 1
            log.warning(
                "file listed in metadata.csv is absent on disk",
                extra={"archive_name": row["archive_name"]},
            )
            continue

        doc_id = doc_id_for(row)
        out_path = out_dir / f"{doc_id}.json"
        if not force and already_extracted(out_path, path):
            stats["skipped"] += 1
            continue

        meta = {
            k: row.get(k)
            for k in (
                "cik",
                "accession",
                "company_name",
                "label",
                "date_filed",
                "parties",
                "amend",
                "restate",
                "joinder",
                "termination",
            )
        }
        try:
            ex = extract(path, doc_id, meta)
        except Exception as exc:  # one bad file must not stop the batch
            stats["failed"] += 1
            log.error("extraction failed", extra={"doc_id": doc_id, "error": repr(exc)})
            continue

        out_path.write_text(json.dumps(to_json(ex), indent=2))
        stats["extracted"] += 1
        stats["clauses"] += len(ex.clauses)
        log.info(
            "extracted",
            extra={
                "doc_id": doc_id,
                "clauses": len(ex.clauses),
                "chars": len(ex.canonical_text),
                "label": row["label"],
            },
        )

    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    # Default is deliberately small. 28,817 documents is a later decision, made
    # once the output has been eyeballed on a handful (guide: prove the pipeline
    # before scaling).
    ap.add_argument("--limit", type=int, default=10, help="documents to extract")
    ap.add_argument("--out", type=Path, default=settings.processed_dir / "contracts")
    ap.add_argument(
        "--force",
        action="store_true",
        help="re-extract even when the output is already valid for these bytes",
    )
    args = ap.parse_args()

    setup_logging()
    stats = run(args.limit, args.out, args.force)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
