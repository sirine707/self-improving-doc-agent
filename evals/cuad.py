"""Load CUAD and score predictions against it.

WHAT CUAD IS
    510 contracts, each asked the same 41 questions by expert annotators. An
    answer is a SPAN -- a character offset into the contract plus the text found
    there. So the task is extractive question answering, not classification:
    "where is the Non-Compete clause in this contract?", not "what type is this
    clause?".

THE FACT THAT SHAPES EVERY METRIC HERE
    Across the 102-contract test split, 4,182 questions are asked and only 1,244
    have an answer. 70% of the time the correct answer is "this category is not
    in this contract" -- the median contract contains 12 of the 41 categories.

    So a model that always answers "not present" is 70% "accurate". Accuracy is
    therefore meaningless, and any score reported without a baseline to compare
    against is meaningless too. Hence presence precision/recall/F1, reported
    separately from span quality.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from config.settings import settings

CUAD_DIR = settings.raw_dir / "cuad_v1"
TEST_SPLIT = CUAD_DIR / "test.json"
FULL_SET = CUAD_DIR / "CUADv1.json"

# CUAD phrases every question as: Highlight the parts (if any) of this contract
# related to "<Category>" that should be reviewed by a lawyer. Details: ...
CATEGORY_RE = re.compile(r'related to "([^"]+)"')


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str

    def chars(self) -> set[int]:
        """Character positions covered, for overlap scoring."""
        return set(range(self.start, self.end))


@dataclass(frozen=True)
class Question:
    """One (contract, category) pair with its gold answers."""

    contract_id: str
    category: str
    question: str
    context: str
    gold: tuple[Span, ...] = field(default_factory=tuple)

    @property
    def has_answer(self) -> bool:
        """Whether this category is present in this contract at all.

        70% of questions are False. That imbalance is the whole reason the
        metrics below separate presence from span quality.
        """
        return bool(self.gold)


def load_questions(path: Path = TEST_SPLIT, limit_contracts: int | None = None) -> list[Question]:
    """Flatten CUAD's nested JSON into one Question per (contract, category)."""
    data = json.loads(path.read_text())["data"]
    if limit_contracts:
        data = data[:limit_contracts]

    out: list[Question] = []
    for contract in data:
        for para in contract["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                m = CATEGORY_RE.search(qa["question"])
                spans = tuple(
                    Span(a["answer_start"], a["answer_start"] + len(a["text"]), a["text"])
                    for a in qa.get("answers", [])
                )
                out.append(
                    Question(
                        contract_id=contract["title"],
                        category=m.group(1) if m else qa["question"][:40],
                        question=qa["question"],
                        context=context,
                        gold=spans,
                    )
                )
    return out


# --- scoring ---------------------------------------------------------------


@dataclass
class Scores:
    """Presence detection and span quality, kept separate on purpose."""

    # Presence: did the system correctly decide the category IS or IS NOT here?
    true_positive: int = 0  # present, and something was predicted
    false_positive: int = 0  # absent, but something was predicted
    false_negative: int = 0  # present, but nothing was predicted
    true_negative: int = 0  # absent, and nothing was predicted

    # Span quality, over the true positives only: were the right WORDS found?
    overlap_sum: float = 0.0
    overlap_n: int = 0

    @property
    def total(self) -> int:
        return self.true_positive + self.false_positive + self.false_negative + self.true_negative

    @property
    def accuracy(self) -> float:
        """Included ONLY to show why it must not be used: always answering
        "not present" scores 0.70 here while finding nothing at all."""
        return (self.true_positive + self.true_negative) / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        """Of the categories flagged as present, how many really were?"""
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else 0.0

    @property
    def recall(self) -> float:
        """Of the categories really present, how many were found?"""
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def span_overlap(self) -> float:
        """Mean character overlap where presence was correctly detected.

        Separate from presence because they fail differently: a system can find
        the right category and quote the wrong sentence, which presence metrics
        alone would score as a clean win.
        """
        return self.overlap_sum / self.overlap_n if self.overlap_n else 0.0

    def as_dict(self) -> dict:
        return {
            "questions": self.total,
            "presence": {
                "precision": round(self.precision, 4),
                "recall": round(self.recall, 4),
                "f1": round(self.f1, 4),
                "accuracy_DO_NOT_USE": round(self.accuracy, 4),
            },
            "span_overlap_on_hits": round(self.span_overlap, 4),
            "counts": {
                "true_positive": self.true_positive,
                "false_positive": self.false_positive,
                "false_negative": self.false_negative,
                "true_negative": self.true_negative,
            },
        }


def overlap(predicted: list[Span], gold: tuple[Span, ...]) -> float:
    """Character-level F1 between predicted and gold spans.

    Character sets, not exact string match: a prediction that catches most of a
    clause but starts a few words late is largely right, and exact match would
    score it identically to a prediction that found nothing.
    """
    if not predicted or not gold:
        return 0.0
    p_chars: set[int] = set().union(*(s.chars() for s in predicted))
    g_chars: set[int] = set().union(*(s.chars() for s in gold))
    if not p_chars or not g_chars:
        return 0.0
    hit = len(p_chars & g_chars)
    if not hit:
        return 0.0
    precision = hit / len(p_chars)
    recall = hit / len(g_chars)
    return 2 * precision * recall / (precision + recall)


def score(questions: list[Question], predict) -> Scores:
    """Run `predict(question) -> list[Span]` over every question and score it."""
    s = Scores()
    for q in questions:
        predicted = predict(q)
        if q.has_answer and predicted:
            s.true_positive += 1
            s.overlap_sum += overlap(predicted, q.gold)
            s.overlap_n += 1
        elif q.has_answer and not predicted:
            s.false_negative += 1
        elif not q.has_answer and predicted:
            s.false_positive += 1
        else:
            s.true_negative += 1
    return s
