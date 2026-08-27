"""BM25 keyword ranking, implemented rather than imported.

WHY BM25 ALONGSIDE EMBEDDINGS
    Dense embeddings are weak at exactly what legal categories need. A
    "Governing Law" clause literally contains the words "governing law"; a
    "Non-Compete" clause contains "compete". Embeddings map those into a
    semantic neighbourhood shared with every other obligation clause, which is
    why dense recall@5 was only 0.60. Lexical matching hits them exactly.

WHAT BM25 IS
    A ranking function over word overlap, with two corrections that plain
    counting lacks:

      saturation  -- the 10th occurrence of "compete" adds less than the 2nd,
                     controlled by k1. Without it, a chunk that repeats a term
                     20 times outranks one that uses it twice in the right place.
      length norm -- a long chunk contains more words and would otherwise win by
                     size alone, controlled by b.

    IDF weights rare words above common ones, so "indemnification" counts for
    far more than "the".

Implemented here rather than pulled in as a dependency because it is ~40 lines,
and the parameters are worth being able to see and defend.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import snowballstemmer

# Split on anything that is not a letter or digit. Deliberately crude: legal
# text is full of hyphenated terms ("non-compete") that this splits into
# "non" + "compete", which is what we want -- a chunk saying "shall not compete"
# should match a query about non-competition.
TOKEN_RE = re.compile(r"[a-z0-9]+")

# Words too common in contracts to carry signal. Kept short on purpose: an
# aggressive stoplist removes terms that are genuinely discriminative in legal
# text ("term", "party", "notice" all matter).
STOPWORDS = frozenset(
    """a an the of to and or in on at by for with as is are be been being this that
    these those it its from any all such shall will may not no if then than""".split()
)


# WHY STEMMING IS NOT OPTIONAL HERE, found by sanity-checking rather than
# assuming: the query "Governing Law. Which state's law governs the contract?"
# scored 0.000 against "governed by and construed in accordance with the laws of
# Delaware". Not one token matched -- "law"/"laws", "governing"/"governed"/
# "governs" are all distinct strings. Legal text is dense with inflections, so
# exact-token BM25 misses the clauses it should be best at.
#
# Snowball (Porter2) rather than hand-rolled suffix stripping. A crude version
# written first was measurably inconsistent -- it collapsed governing/governed
# but not law/laws or compete/competing, because a minimum-stem-length guard
# blocked the short ones. Snowball collapses law/laws, governing/governed,
# compete/competing, terminate/termination and assign/assignment; it still
# misses indemnify/indemnification and warrant/warranty, which no stemmer gets
# entirely right.
_STEMMER = snowballstemmer.stemmer("english")


def tokenize(text: str) -> list[str]:
    return _STEMMER.stemWords(
        [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]
    )


class BM25:
    """BM25-Okapi over a fixed set of documents (here: one contract's chunks)."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        # k1=1.5, b=0.75 are the standard Robertson/Sparck-Jones defaults. Not
        # tuned: tuning them on the test split would be leakage, and the point of
        # this arm is a strong untuned lexical baseline.
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(d) for d in documents]
        self.lengths = [len(d) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.docs) if self.docs else 0.0
        self.freqs = [Counter(d) for d in self.docs]

        n_docs = len(self.docs)
        containing: Counter[str] = Counter()
        for f in self.freqs:
            containing.update(f.keys())
        # Robertson-Sparck-Jones IDF with the +0.5 smoothing, floored at a small
        # positive value: the raw form goes NEGATIVE for terms in more than half
        # the documents, which would let a common word subtract from a score.
        self.idf = {
            term: max(1e-6, math.log((n_docs - n + 0.5) / (n + 0.5) + 1.0))
            for term, n in containing.items()
        }

    def scores(self, query: str) -> list[float]:
        """BM25 score of every document against the query."""
        q_terms = tokenize(query)
        out = []
        for freq, length in zip(self.freqs, self.lengths, strict=True):
            s = 0.0
            for term in q_terms:
                if term not in freq:
                    continue
                tf = freq[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
                s += idf * tf * (self.k1 + 1) / denom
            out.append(s)
        return out
