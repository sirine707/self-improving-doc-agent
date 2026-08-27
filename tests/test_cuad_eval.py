"""Tests for the CUAD scorer.

The metrics are what every later claim about the model rests on, so they are
tested against hand-computable cases rather than trusted.
"""

from __future__ import annotations

import pytest

from evals.baselines import always_absent, always_present_whole_contract
from evals.cuad import Question, Span, load_questions, overlap, score


def q(gold: tuple[Span, ...] = (), context: str = "x" * 100) -> Question:
    return Question(
        contract_id="c", category="Non-Compete", question="...", context=context, gold=gold
    )


# --- presence counting -----------------------------------------------------


def test_present_and_predicted_is_a_true_positive():
    s = score([q(gold=(Span(0, 5, "xxxxx"),))], lambda _: [Span(0, 5, "xxxxx")])
    assert (s.true_positive, s.false_positive, s.false_negative, s.true_negative) == (1, 0, 0, 0)


def test_present_and_missed_is_a_false_negative():
    s = score([q(gold=(Span(0, 5, "xxxxx"),))], always_absent)
    assert (s.true_positive, s.false_negative) == (0, 1)


def test_absent_and_predicted_is_a_false_positive():
    s = score([q()], lambda _: [Span(0, 5, "xxxxx")])
    assert (s.false_positive, s.true_negative) == (1, 0)


def test_absent_and_not_predicted_is_a_true_negative():
    s = score([q()], always_absent)
    assert s.true_negative == 1


# --- the imbalance trap ----------------------------------------------------


def test_always_absent_scores_high_accuracy_and_zero_recall():
    """The reason accuracy is banned here. 7 absent, 3 present: predicting
    nothing gives 0.70 accuracy while finding nothing at all."""
    questions = [q() for _ in range(7)] + [q(gold=(Span(0, 5, "xxxxx"),)) for _ in range(3)]
    s = score(questions, always_absent)
    assert s.accuracy == pytest.approx(0.70)
    assert s.recall == 0.0
    assert s.f1 == 0.0


def test_predicting_everything_is_the_metric_self_test():
    """MUST give recall 1.0 and precision equal to the share of answered
    questions. If it does not, the scorer is broken, not the model."""
    questions = [q() for _ in range(7)] + [q(gold=(Span(0, 5, "xxxxx"),)) for _ in range(3)]
    s = score(questions, always_present_whole_contract)
    assert s.recall == 1.0
    assert s.precision == pytest.approx(0.30)


# --- span overlap ----------------------------------------------------------


def test_exact_span_overlap_is_one():
    assert overlap([Span(10, 20, "")], (Span(10, 20, ""),)) == pytest.approx(1.0)


def test_disjoint_spans_score_zero():
    assert overlap([Span(0, 10, "")], (Span(50, 60, ""),)) == 0.0


def test_partial_overlap_is_partial_credit():
    """A prediction catching half a clause is largely right; exact match would
    score it the same as finding nothing."""
    v = overlap([Span(0, 10, "")], (Span(5, 15, ""),))
    assert 0.4 < v < 0.6


def test_overpredicting_costs_precision():
    """Predicting the whole contract to catch a 10-character clause should score
    poorly, not perfectly."""
    assert overlap([Span(0, 1000, "")], (Span(0, 10, ""),)) < 0.05


def test_empty_prediction_scores_zero():
    assert overlap([], (Span(0, 10, ""),)) == 0.0


# --- real data -------------------------------------------------------------


def test_loads_real_cuad_with_valid_offsets():
    questions = load_questions(limit_contracts=2)
    assert len(questions) == 82  # 2 contracts x 41 categories
    assert len({x.category for x in questions}) == 41
    for x in questions:
        for g in x.gold:
            assert x.context[g.start : g.end] == g.text


def test_most_questions_have_no_answer():
    """Documents the imbalance as a fact about the dataset, so a future change
    that silently drops unanswered questions fails here."""
    questions = load_questions(limit_contracts=20)
    share = sum(x.has_answer for x in questions) / len(questions)
    assert 0.25 < share < 0.40
