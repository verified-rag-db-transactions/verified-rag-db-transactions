"""Retrievers for the app.

load_retriever() returns the hybrid retriever of A5 (corpus/hybrid_retriever.py: BM25 + bge-base +
cross-encoder) when its index is next to the chunks (data/index/ beside data/chunks/, made by
corpus/prepare_data.py or corpus/build_index.py), and plain BM25 over the chunks otherwise, so the
app and the offline tests still run without the index and the models.

The tokenizer and the passage text come from corpus/hybrid_retriever.py, so BM25 here
and the BM25 stage of the hybrid retriever cannot drift apart. That module needs only
numpy and rank_bm25 at import (the models load lazily), so an app image needs
corpus/hybrid_retriever.py next to app/.
"""
import json
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "corpus"))
from hybrid_retriever import passage_text as index_text  # noqa: E402
from hybrid_retriever import tokenize  # noqa: E402

PG_VERSIONS = ("13", "15", "17")


def load_retriever(chunks_path):
    """(retriever, name): the hybrid retriever if the A5 index is next to the chunks, else BM25."""
    chunks_path = Path(chunks_path)
    if (chunks_path.parent.parent / "index" / "meta.json").exists():
        from hybrid_retriever import HybridRetriever  # imports torch, so only when the index is there
        return HybridRetriever.from_file(chunks_path), "hybrid"
    return BM25Retriever.from_file(chunks_path), "bm25"


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        tokens = [tokenize(index_text(c)) for c in chunks]
        self.token_sets = [set(t) for t in tokens]
        self.bm25 = BM25Okapi(tokens)

    @classmethod
    def from_file(cls, path):
        return cls(load_chunks(path))

    def search(self, query, k=6, system=None, version=None):
        """Top-k chunks for the query as dicts with an added `retrieval_score`.

        system: None, "postgresql" or "sqlite". Chunks tagged "both" match either.
        version: None, or "13", "15" or "17": PostgreSQL doc and code chunks of other versions are
        left out, as in HybridRetriever.search (Stack Exchange answers have no version and stay).
        """
        q = tokenize(query)
        scores = self.bm25.get_scores(q)
        q = set(q)
        order = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        hits = []
        for i in order:
            c = self.chunks[i]
            if system and c["system"] not in (system, "both"):
                continue
            if version and c["system"] == "postgresql" and c.get("version") not in (None, version):
                continue
            # BM25 idf can be <= 0 for very common words, so require a shared word instead of score > 0.
            if not q & self.token_sets[i]:
                continue
            hits.append({**c, "retrieval_score": float(scores[i])})
            if len(hits) == k:
                break
        return hits
