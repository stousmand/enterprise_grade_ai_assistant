"""An in-memory stand-in for the Pinecone client, index and inference API.

Embeddings are bag-of-words vectors over a fixed vocabulary, queries score by
dot product (dense plus sparse, like a dotproduct index), and rerank counts
query words in the document. Every call is recorded.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from assistant.retrieval.bm25 import tokenize

VOCABULARY = [
    "leave", "annual", "certificate", "outage", "failover", "dispute", "card", "audit",
    "reindex", "vpn", "rate", "limit", "incident", "policy", "payment", "security",
]


def embed_text(text: str) -> list[float]:
    tokens = tokenize(text)
    return [float(tokens.count(word)) for word in VOCABULARY]


def _matches(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    for key, condition in (filters or {}).items():
        value = metadata.get(key)
        if isinstance(condition, dict):
            if "$eq" in condition and value != condition["$eq"]:
                return False
            if "$in" in condition and value not in condition["$in"]:
                return False
        elif value != condition:
            return False
    return True


@dataclass
class FakeIndex:
    vectors: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    queries: list[dict[str, Any]] = field(default_factory=list)
    upserts: list[dict[str, Any]] = field(default_factory=list)
    fail_with: Exception | None = None

    def upsert(self, *, vectors, namespace, **kwargs):
        self.upserts.append({"namespace": namespace, "vectors": vectors, **kwargs})
        for vector in vectors:
            self.vectors.setdefault(namespace, {})[vector["id"]] = vector

    def describe_index_stats(self):
        count = sum(len(vectors) for vectors in self.vectors.values())
        return SimpleNamespace(total_vector_count=count)

    def query(self, **kwargs):
        self.queries.append(kwargs)
        if self.fail_with:
            raise self.fail_with
        dense, sparse = kwargs["vector"], kwargs.get("sparse_vector")
        scored = []
        for vector in self.vectors.get(kwargs["namespace"], {}).values():
            if not _matches(vector["metadata"], kwargs.get("filter")):
                continue
            score = sum(a * b for a, b in zip(dense, vector["values"], strict=True))
            if sparse and "sparse_values" in vector:
                stored = dict(zip(*vector["sparse_values"].values(), strict=True))
                score += sum(v * stored.get(i, 0.0) for i, v in zip(*sparse.values(), strict=True))
            match = SimpleNamespace(id=vector["id"], score=score, metadata=vector["metadata"])
            scored.append(match)
        scored.sort(key=lambda match: match.score, reverse=True)
        return SimpleNamespace(matches=scored[: kwargs["top_k"]])


@dataclass
class FakeInference:
    embed_calls: list[dict[str, Any]] = field(default_factory=list)
    rerank_calls: list[dict[str, Any]] = field(default_factory=list)

    def embed(self, *, model, inputs, parameters):
        self.embed_calls.append({"model": model, "inputs": inputs, "parameters": parameters})
        return [SimpleNamespace(values=embed_text(text)) for text in inputs]

    def rerank(self, *, model, query, documents, top_n, **kwargs):
        call = {"model": model, "query": query, "documents": documents, "top_n": top_n}
        self.rerank_calls.append({**call, **kwargs})
        words = set(tokenize(query))
        scores = [
            (index, float(sum(token in words for token in tokenize(doc["text"]))))
            for index, doc in enumerate(documents)
        ]
        scores.sort(key=lambda pair: pair[1], reverse=True)
        return SimpleNamespace(
            data=[SimpleNamespace(index=i, score=s) for i, s in scores[:top_n]]
        )


@dataclass
class FakePinecone:
    index: FakeIndex = field(default_factory=FakeIndex)
    inference: FakeInference = field(default_factory=FakeInference)
    indexes: set[str] = field(default_factory=set)
    created: list[dict[str, Any]] = field(default_factory=list)

    def has_index(self, name):
        return name in self.indexes

    def create_index(self, **kwargs):
        self.created.append(kwargs)
        self.indexes.add(kwargs["name"])

    def Index(self, name):  # noqa: N802 - matches the Pinecone client
        return self.index
