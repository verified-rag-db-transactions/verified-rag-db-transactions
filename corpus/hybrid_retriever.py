# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A5: hybrid retriever over the A4 chunks (BM25 + bge-base-en-v1.5 + cross-encoder reranker).

search(query, k, system) runs:
  1. the system filter (system None, "postgresql" or "sqlite"; chunks tagged "both" match either),
  2. BM25 top 50 (same tokenizer and passage text as app/retrieval.py) and dense top 50
     (bge-base-en-v1.5 with its query instruction, cosine against data/index/embeddings.npy),
  3. reciprocal rank fusion (k = 60) of the two lists,
  4. a cross-encoder rerank of the top 30 fused chunks, and returns the top k.
Each hit is the chunk dict plus `retrieval_score` (reranker score, a logit), `bm25_rank` and
`dense_rank` (1-based rank in each first-stage list after the filter, None if not in it).

Model revisions are pinned so a rebuild and every query use the same weights. The
reranker is chosen with the RERANK_MODEL environment variable (one of RERANKERS, or
"none" to return the fused order). The index must match the chunks file: a changed
chunks.jsonl or another embedding revision raises StaleIndexError.

This module needs only numpy, rank_bm25 and sentence-transformers, so the app can
import it without the corpus helpers.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
EMBED_DIM = 768
MAX_SEQ_LENGTH = 512
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RERANKERS = {   # model id -> pinned Hugging Face commit
    "BAAI/bge-reranker-base": "2cfc18c9415c912f9d8155881c133215df768a70",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FIRST_STAGE_K = 50
RRF_K = 60
RERANK_TOP = 30

TOKEN = re.compile(r"[a-z0-9_]+")


class StaleIndexError(RuntimeError):
    """The index in data/index/ was not built from this chunks file with these models."""


def tokenize(text):
    return TOKEN.findall(text.lower())


def passage_text(chunk):
    # Same as index_text in app/retrieval.py: the text alone often does not name its page or function.
    head = [chunk.get("title") or "", chunk.get("section") or "", " ".join(chunk.get("symbols") or [])]
    return " ".join(head) + " " + chunk["text"]


def ids_sha256(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def read_chunks(path):
    """(chunks, sha256 of the file). Split on newlines only, like reading the file line by line."""
    raw = Path(path).read_bytes()
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line], hashlib.sha256(raw).hexdigest()


def load_index(chunks_path, index_dir):
    """(chunks, embeddings, meta), or StaleIndexError if the index does not belong to the chunks."""
    index_dir = Path(index_dir)
    for p in (index_dir / "meta.json", index_dir / "embeddings.npy"):
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing: build it with corpus/build_index.py")
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    chunks, sha = read_chunks(chunks_path)
    problems = []
    if meta.get("chunks_sha256") != sha:
        problems.append(f"chunks file sha256 {sha[:12]} != {str(meta.get('chunks_sha256'))[:12]} in meta")
    if meta.get("chunk_count") != len(chunks):
        problems.append(f"{len(chunks)} chunks != {meta.get('chunk_count')} in meta")
    if meta.get("chunk_ids_sha256") != ids_sha256([c["chunk_id"] for c in chunks]):
        problems.append("chunk ids or their order differ from meta")
    if (meta.get("embed_model"), meta.get("embed_revision")) != (EMBED_MODEL, EMBED_REVISION):
        problems.append(f"index built with {meta.get('embed_model')}@{meta.get('embed_revision')}, "
                        f"retriever uses {EMBED_MODEL}@{EMBED_REVISION}")
    if problems:
        raise StaleIndexError("stale index, rebuild with corpus/build_index.py: " + "; ".join(problems))
    emb = np.load(index_dir / "embeddings.npy")
    if emb.shape != (len(chunks), EMBED_DIM) or emb.dtype != np.float32:
        raise StaleIndexError(f"embeddings {emb.shape} {emb.dtype}, expected ({len(chunks)}, {EMBED_DIM}) float32")
    return chunks, emb, meta


def load_embedder():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu")
    m.max_seq_length = MAX_SEQ_LENGTH
    return m


def load_reranker(name):
    if name == "none":
        return None
    if name not in RERANKERS:
        raise ValueError(f"reranker {name!r} has no pinned revision; use one of {sorted(RERANKERS)} or 'none'")
    import torch
    from sentence_transformers import CrossEncoder
    # Identity keeps the raw logit: a sigmoid can saturate at 1.0 and tie the best hits.
    return CrossEncoder(name, revision=RERANKERS[name], device="cpu", max_length=MAX_SEQ_LENGTH,
                        activation_fn=torch.nn.Identity())


class HybridRetriever:
    def __init__(self, chunks, embeddings, reranker=None):
        self.chunks = chunks
        self.embeddings = embeddings
        tokens = [tokenize(passage_text(c)) for c in chunks]
        self.token_sets = [set(t) for t in tokens]
        self.bm25 = BM25Okapi(tokens)
        systems = np.array([c["system"] for c in chunks])
        self.allowed = {None: np.ones(len(chunks), bool)}
        for s in ("postgresql", "sqlite"):
            self.allowed[s] = (systems == s) | (systems == "both")
        self.embedder = load_embedder()
        self.reranker_name = reranker or os.environ.get("RERANK_MODEL") or DEFAULT_RERANKER
        self.reranker = load_reranker(self.reranker_name)
        self.last_timings = {}

    @classmethod
    def from_files(cls, chunks_path, index_dir, reranker=None):
        chunks, emb, _ = load_index(chunks_path, index_dir)
        return cls(chunks, emb, reranker)

    @classmethod
    def from_file(cls, chunks_path, index_dir=None, reranker=None):
        """Drop-in for BM25Retriever.from_file: the index defaults to data/index/ next to data/chunks/."""
        chunks_path = Path(chunks_path)
        return cls.from_files(chunks_path, index_dir or chunks_path.parent.parent / "index", reranker)

    @classmethod
    def from_dir(cls, index_dir, chunks_path=None, reranker=None):
        index_dir = Path(index_dir)
        return cls.from_files(chunks_path or index_dir.parent / "chunks" / "chunks.jsonl", index_dir, reranker)

    def _bm25(self, query, allowed):
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        q = set(q)
        out = []
        for i in np.argsort(-scores, kind="stable"):
            # BM25 idf can be <= 0 for very common words, so require a shared word (as app/retrieval.py does).
            if allowed[i] and q & self.token_sets[i]:
                out.append(int(i))
                if len(out) == FIRST_STAGE_K:
                    break
        return out

    def _dense(self, query, allowed):
        q = self.embedder.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)[0].astype(np.float32)
        sims = np.where(allowed, self.embeddings @ q, -np.inf)
        return [int(i) for i in np.argsort(-sims, kind="stable")[:FIRST_STAGE_K] if allowed[i]]

    def search(self, query, k=6, system=None):
        """Top-k chunks for the query as dicts with `retrieval_score`, `bm25_rank` and `dense_rank`.

        system: None, "postgresql" or "sqlite". Chunks tagged "both" match either.
        """
        if system not in self.allowed:
            raise ValueError(f"system must be None, 'postgresql' or 'sqlite', not {system!r}")
        allowed = self.allowed[system]
        t0 = time.perf_counter()
        bm25 = self._bm25(query, allowed)
        t1 = time.perf_counter()
        dense = self._dense(query, allowed)
        t2 = time.perf_counter()
        fused = {}
        for ranked in (bm25, dense):
            for rank, i in enumerate(ranked, 1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
        top = sorted(fused, key=lambda i: (-fused[i], i))[:RERANK_TOP]
        if self.reranker is not None and top:
            scores = self.reranker.predict([(query, passage_text(self.chunks[i])) for i in top],
                                           batch_size=RERANK_TOP, show_progress_bar=False)
            scores = [float(s) for s in np.asarray(scores).reshape(-1)]
        else:
            scores = [fused[i] for i in top]
        t3 = time.perf_counter()
        order = sorted(range(len(top)), key=lambda j: (-scores[j], j))[:k]   # ties keep the fused order
        bm25_rank = {i: r for r, i in enumerate(bm25, 1)}
        dense_rank = {i: r for r, i in enumerate(dense, 1)}
        self.last_timings = {"bm25_s": t1 - t0, "dense_s": t2 - t1, "rerank_s": t3 - t2, "total_s": t3 - t0}
        return [{**self.chunks[top[j]], "retrieval_score": scores[j],
                 "bm25_rank": bm25_rank.get(top[j]), "dense_rank": dense_rank.get(top[j])} for j in order]
