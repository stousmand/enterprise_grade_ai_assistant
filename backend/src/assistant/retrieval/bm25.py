"""Tokenizing and BM25 sparse vectors, shared by Pinecone and the local fallback.

Written here instead of using pinecone-text's encoder, which downloads NLTK data
at runtime: this needs no network, and the fallback (BE-10) tokenizes exactly
the same way as the sparse vectors in Pinecone.
"""

import math
import re
import zlib
from collections import Counter
from collections.abc import Iterable

from pydantic import BaseModel

_WORD = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a an and are as at be been but by can do does for from has have how i if in into is
    it its may must no not of on or our should so than that the their them then there these
    they this to was we were what when where which who will with you your""".split()
)


def _stem(word: str) -> str:
    """Light plural stripping, so "outages" matches "outage"."""
    if word.endswith("'s"):
        word = word[:-2]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase words without stopwords, lightly stemmed."""
    return [_stem(word) for word in _WORD.findall(text.lower()) if word not in STOPWORDS]


def token_id(token: str) -> int:
    """A stable 32-bit index for a token in a sparse vector."""
    return zlib.crc32(token.encode())


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]

    def scaled(self, factor: float) -> "SparseVector":
        return SparseVector(indices=self.indices, values=[v * factor for v in self.values])

    def is_empty(self) -> bool:
        return not self.indices


def _sparse(weights: dict[int, float]) -> SparseVector:
    pairs = sorted((index, value) for index, value in weights.items() if value > 0)
    return SparseVector(indices=[i for i, _ in pairs], values=[v for _, v in pairs])


class BM25Encoder:
    """BM25 split into a document side and a query side, so a dot product gives the score.

    Documents carry the saturated term frequency; queries carry each term's IDF,
    normalised to sum to 1.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_count = 0
        self.avg_length = 0.0
        self.doc_freq: Counter[int] = Counter()

    def fit(self, texts: Iterable[str]) -> "BM25Encoder":
        lengths = []
        for text in texts:
            tokens = tokenize(text)
            lengths.append(len(tokens))
            self.doc_freq.update({token_id(token) for token in tokens})
        self.doc_count = len(lengths)
        self.avg_length = sum(lengths) / len(lengths) if lengths else 0.0
        return self

    def idf(self, index: int) -> float:
        return math.log((self.doc_count + 1) / (self.doc_freq[index] + 0.5))

    def encode_document(self, text: str) -> SparseVector:
        tokens = tokenize(text)
        if not tokens or not self.doc_count:
            return SparseVector(indices=[], values=[])
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_length)
        counts = Counter(token_id(token) for token in tokens)
        return _sparse({i: tf * (self.k1 + 1) / (tf + norm) for i, tf in counts.items()})

    def encode_query(self, text: str) -> SparseVector:
        indices = {token_id(token) for token in tokenize(text)}
        weights = {i: self.idf(i) for i in indices}
        total = sum(w for w in weights.values() if w > 0)
        if not total:
            return SparseVector(indices=[], values=[])
        return _sparse({i: w / total for i, w in weights.items()})
