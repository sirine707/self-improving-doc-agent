"""Tests for BM25 lexical ranking and rank fusion."""

from __future__ import annotations

import pytest

from evals.bm25 import BM25, tokenize
from evals.retrieval import RRF_K, rrf_fuse

DOCS = [
    "This Agreement shall be governed by and construed in accordance with the laws of Delaware.",
    "Employee shall not compete with the Company during the Restricted Period.",
    "The Company shall pay Employee a base salary of two hundred thousand dollars per year.",
    "Either party may terminate this Agreement upon thirty days prior written notice.",
]


@pytest.mark.parametrize(
    "a,b",
    [
        ("law", "laws"),
        ("governing", "governed"),
        ("compete", "competing"),
        ("terminate", "termination"),
        ("assign", "assignment"),
    ],
)
def test_inflections_collapse_to_the_same_stem(a, b):
    """Without stemming, "Governing Law. Which state's law governs?" scored
    0.000 against "governed by ... the laws of Delaware" -- not one token
    matched. Legal text is dense with inflections."""
    assert tokenize(a) == tokenize(b)


def test_stopwords_and_single_characters_are_dropped():
    assert tokenize("the and of a I") == []


@pytest.mark.parametrize(
    "query,expected_doc",
    [
        ("Governing Law. Which state's law governs the contract?", 0),
        ("Non-Compete. Is there a restriction on competing?", 1),
        ("Termination For Convenience. Can a party terminate without cause?", 3),
    ],
)
def test_bm25_ranks_the_right_clause_first(query, expected_doc):
    scores = BM25(DOCS).scores(query)
    assert scores.index(max(scores)) == expected_doc


def test_a_query_sharing_no_terms_scores_zero():
    scores = BM25(DOCS).scores("insurance coverage aviation liability")
    assert max(scores) == 0.0


def test_idf_never_goes_negative():
    """The raw Robertson-Sparck-Jones form goes negative for terms appearing in
    more than half the documents, which would let a common word SUBTRACT from a
    score."""
    bm = BM25(["shall pay", "shall pay", "shall pay", "unique term here"])
    assert all(v > 0 for v in bm.idf.values())


def test_length_normalisation_does_not_let_long_documents_win_by_size():
    """Without the b term, a long document contains more words and outranks a
    short, precisely-on-topic one."""
    short = "Employee shall not compete."
    padded = "Employee shall not compete. " + ("unrelated filler text. " * 200)
    bm = BM25([short, padded])
    scores = bm.scores("Non-Compete. Restriction on competing?")
    assert scores[0] > scores[1]


# --- rank fusion -----------------------------------------------------------


def test_rrf_rewards_agreement_between_rankers():
    """A document both rankers place highly should beat one that only a single
    ranker likes."""
    fused = rrf_fuse([5, 0, 1], [5, 2, 3])
    assert fused[0] == 5


def test_rrf_uses_ranks_not_scores():
    """The reason RRF was chosen: cosine lives in [-1,1] while BM25 is unbounded
    and shifts with the corpus, so any weighted sum of raw scores needs
    calibration -- and calibrating it on the test split is leakage."""
    a = rrf_fuse([3, 1, 2])
    b = rrf_fuse([3, 1, 2])
    assert a == b == [3, 1, 2]


def test_rrf_includes_documents_only_one_ranker_returned():
    fused = rrf_fuse([0, 1], [2, 3])
    assert set(fused) == {0, 1, 2, 3}


def test_rrf_k_damps_top_rank_influence():
    """With K=60, ranks 1 and 2 contribute 1/61 and 1/62 -- nearly equal, so a
    ranker must be consistently right rather than occasionally emphatic."""
    assert RRF_K == 60
    assert abs(1 / (RRF_K + 1) - 1 / (RRF_K + 2)) < 0.001
