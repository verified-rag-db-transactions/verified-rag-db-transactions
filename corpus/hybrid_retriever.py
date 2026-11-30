# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A5: hybrid retriever over the A4 chunks (BM25 + bge-base-en-v1.5 + cross-encoder reranker).

search(query, k, system) runs:
  1. the system filter (system None or "" for all, "postgresql" or "sqlite"; chunks tagged
     "both" match either), applied before any cut,
  2. BM25 top max(50, k) (same tokenizer and passage text as app/retrieval.py) and dense top
     max(50, k) (bge-base-en-v1.5 with its query instruction, cosine against data/index/embeddings.npy),
  3. reciprocal rank fusion (k = 60) of the two lists,
  4. a cross-encoder rerank of the top max(30, k) fused chunks, and returns the top k.
It returns k hits whenever the filter allows at least k chunks, never fewer because of the
query: there is no score threshold, so an off-topic query still gets k hits (see search()).
Each hit is the chunk dict plus `retrieval_score` (reranker score, a logit), `bm25_rank` and
`dense_rank` (1-based rank in each first-stage list after the filter, None if not in it).

Model revisions are pinned so a rebuild and every query use the same weights. The
reranker is chosen with the RERANK_MODEL environment variable (one of RERANKERS, or
"none" to return the fused order). The index must match the chunks file and this code:
load_index raises StaleIndexError if chunks.jsonl, the embedding revision, embeddings.npy
(embeddings_sha256), the passage text or the query instruction (format_sha256) differ from
the build, or if meta.json predates one of these fields.

This module imports numpy and rank_bm25; load_embedder and load_reranker also import
sentence-transformers and torch. It does not need the corpus helpers, so the app can import it.
"""
import hashlib
import io
import json
import operator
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


def format_sha256(chunks):
    """sha256 of what the index was built from besides the weights: every passage as embedded
    (passage_text, in chunk order) and the query instruction used against those passages.

    A change to passage_text or QUERY_INSTRUCTION changes it; an edit to comments does not.
    """
    h = hashlib.sha256(json.dumps({"query_instruction": QUERY_INSTRUCTION}).encode("utf-8"))
    for c in chunks:
        h.update(b"\0" + passage_text(c).encode("utf-8"))
    return h.hexdigest()


def ids_sha256(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def read_chunks(path):
    """(chunks, sha256 of the file). Split on newlines only, like reading the file line by line."""
    raw = Path(path).read_bytes()
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line], hashlib.sha256(raw).hexdigest()


def load_index(chunks_path, index_dir):
    """(chunks, embeddings, meta), or StaleIndexError if the index does not belong to the chunks
    or was built with another embedding revision, passage text or query instruction."""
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
    if (meta.get("max_seq_length"), meta.get("normalized")) != (MAX_SEQ_LENGTH, True):
        problems.append(f"index built with max_seq_length {meta.get('max_seq_length')}, normalized "
                        f"{meta.get('normalized')}; retriever uses {MAX_SEQ_LENGTH}, True")
    for key in ("embeddings_sha256", "format_sha256"):
        if key not in meta:
            problems.append(f"meta.json has no {key} (written by an older build_index.py)")
    # only blame the code when the chunks themselves match the build
    if "format_sha256" in meta and meta.get("chunks_sha256") == sha and meta["format_sha256"] != format_sha256(chunks):
        what = "query instruction" if meta.get("query_instruction", QUERY_INSTRUCTION) != QUERY_INSTRUCTION \
            else "passage text or query instruction"
        problems.append(f"{what} differs from the build (format_sha256)")
    data = (index_dir / "embeddings.npy").read_bytes()
    if "embeddings_sha256" in meta and meta["embeddings_sha256"] != hashlib.sha256(data).hexdigest():
        problems.append("embeddings.npy differs from the file the build wrote (embeddings_sha256)")
    if problems:
        raise StaleIndexError("stale index, rebuild with corpus/build_index.py: " + "; ".join(problems))
    emb = np.load(io.BytesIO(data))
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

    def _bm25(self, query, allowed, n=FIRST_STAGE_K):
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
                if len(out) == n:
                    break
        return out

    def _dense(self, query, allowed, n=FIRST_STAGE_K):
        q = self.embedder.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)[0].astype(np.float32)
        sims = np.where(allowed, self.embeddings @ q, -np.inf)
        return [int(i) for i in np.argsort(-sims, kind="stable")[:n] if allowed[i]]

    def search(self, query, k=6, system=None):
        """Top-k chunks for the query as dicts with `retrieval_score`, `bm25_rank` and `dense_rank`.

        system: None (or "", as in app/retrieval.py) for all chunks, "postgresql" or "sqlite".
        Chunks tagged "both" match either. Any other value raises ValueError, as does k < 1.

        Always returns k hits (fewer only if the filter allows fewer than k chunks): there is no
        relevance cut-off, so an off-topic query also gets k hits. `retrieval_score` is the raw
        reranker logit (no sigmoid), a score of the (query, chunk) pair that is not normalized
        within the query, so a caller can use it as an off-topic signal: e.g. treat a top hit
        below a threshold tuned on labelled questions as "no answer in the corpus". This module
        sets no threshold. It depends on the reranker (RERANK_MODEL); with RERANK_MODEL=none the
        score is the fused RRF score, which is rank-based and useless for this.
        """
        if system == "":
            system = None
        if system not in self.allowed:
            raise ValueError(f"system must be None, '', 'postgresql' or 'sqlite', not {system!r}")
        k = operator.index(k)
        if k < 1:
            raise ValueError(f"k must be at least 1, not {k}")
        allowed = self.allowed[system]
        first_k, rerank_n = max(FIRST_STAGE_K, k), max(RERANK_TOP, k)
        t0 = time.perf_counter()
        bm25 = self._bm25(query, allowed, first_k)
        t1 = time.perf_counter()
        dense = self._dense(query, allowed, first_k)
        t2 = time.perf_counter()
        fused = {}
        for ranked in (bm25, dense):
            for rank, i in enumerate(ranked, 1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
        top = sorted(fused, key=lambda i: (-fused[i], i))[:rerank_n]
        if self.reranker is not None and top:
            scores = self.reranker.predict([(query, passage_text(self.chunks[i])) for i in top],
                                           batch_size=min(rerank_n, 32), show_progress_bar=False)
            scores = [float(s) for s in np.asarray(scores).reshape(-1)]
        else:
            scores = [fused[i] for i in top]
        t3 = time.perf_counter()
        order = sorted(range(len(top)), key=lambda j: (-scores[j], j))[:k]   # ties keep the fused order
        bm25_rank = {i: r for r, i in enumerate(bm25, 1)}
        dense_rank = {i: r for r, i in enumerate(dense, 1)}
        self.last_timings = {"bm25_s": t1 - t0, "dense_s": t2 - t1, "rerank_s": t3 - t2, "total_s": t3 - t0,
                             "reranked": len(top) if self.reranker is not None else 0}
        return [{**self.chunks[top[j]], "retrieval_score": scores[j],
                 "bm25_rank": bm25_rank.get(top[j]), "dense_rank": dense_rank.get(top[j])} for j in order]
