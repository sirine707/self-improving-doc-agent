"""Trivial predictors, run before any model touches this benchmark.

WHY BASELINES COME FIRST
    70% of CUAD questions have no answer. So "always say not present" scores 70%
    accuracy while finding nothing whatsoever. Without that number written down,
    a model scoring 72% looks like a result instead of what it is.

    A baseline is also how you catch a broken metric. If "always predict
    everything" does not get recall 1.0, the scorer is wrong, not the model.

Run:
    python -m evals.baselines --contracts 20
"""

from __future__ import annotations

import argparse
import json

from evals.cuad import Question, Span, load_questions, score


def always_absent(_: Question) -> list[Span]:
    """Predict nothing, ever.

    The floor. Any real system must beat this on recall -- it cannot beat it on
    accuracy by much, which is the point being demonstrated.
    """
    return []


def always_present_whole_contract(q: Question) -> list[Span]:
    """Predict the entire contract for every category.

    The ceiling on recall, and a metric self-test: this MUST score recall 1.0 and
    precision 0.30 (the share of questions that have answers). If it does not,
    the scorer has a bug.
    """
    return [Span(0, len(q.context), q.context)]


def first_paragraph(q: Question) -> list[Span]:
    """Predict the first 300 characters for every category.

    A plausible-looking-but-useless system. Catches a metric that rewards
    overlap without regard to whether the right region was found: the contract's
    opening happens to contain the answer for "Document Name", "Parties" and
    "Agreement Date", so this scores non-zero for honest reasons and zero for
    the other 38 categories.
    """
    return [Span(0, min(300, len(q.context)), q.context[:300])]


BASELINES = {
    "always_absent": always_absent,
    "always_present_whole_contract": always_present_whole_contract,
    "first_paragraph": first_paragraph,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contracts", type=int, default=20, help="test contracts to score")
    args = ap.parse_args()

    questions = load_questions(limit_contracts=args.contracts)
    present = sum(q.has_answer for q in questions)
    print(
        json.dumps(
            {
                "dataset": {
                    "contracts": args.contracts,
                    "questions": len(questions),
                    "with_an_answer": present,
                    "share_with_answer": round(present / len(questions), 4),
                }
            },
            indent=2,
        )
    )
    for name, fn in BASELINES.items():
        print(f"\n{name}:")
        print(json.dumps(score(questions, fn).as_dict(), indent=2))


if __name__ == "__main__":
    main()
