"""Placeholder retriever: BM25 over the A4 chunks.

This stands in for the hybrid index (A5: BM25 + bge-base + cross-encoder) so the
front end can run end to end now. Anything with the same `search` signature can
replace it.
"""
import json
import re

from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text):
    return TOKEN.findall(text.lower())


def index_text(chunk):
    # The text alone often does not name its page or function (corpus/README.md), so prefix them.
    head = [chunk.get("title") or "", chunk.get("section") or "", " ".join(chunk.get("symbols") or [])]
    return " ".join(head) + " " + chunk["text"]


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

    def search(self, query, k=6, system=None):
        """Top-k chunks for the query as dicts with an added `retrieval_score`.

        system: None, "postgresql" or "sqlite". Chunks tagged "both" match either.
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
            # BM25 idf can be <= 0 for very common words, so require a shared word instead of score > 0.
            if not q & self.token_sets[i]:
                continue
            hits.append({**c, "retrieval_score": float(scores[i])})
            if len(hits) == k:
                break
        return hits
