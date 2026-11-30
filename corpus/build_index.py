# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A5: embed every chunk in data/chunks/chunks.jsonl with bge-base-en-v1.5, written to data/index/.

The passage text is the title, section and symbols followed by the chunk text (the same
text BM25 indexes). Embeddings are L2-normalized float32 rows in chunk order
(embeddings.npy). meta.json records the chunks file sha256 and chunk id hash (so the
retriever can refuse a stale index), the model id and pinned revision, the dimension,
library versions and build time.

Usage: python corpus/build_index.py
"""
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np

from build_chunks import OUT as CHUNKS
from common import ROOT
from hybrid_retriever import (EMBED_DIM, EMBED_MODEL, EMBED_REVISION, MAX_SEQ_LENGTH, ids_sha256,
                              load_embedder, passage_text, read_chunks)

INDEX = ROOT / "data" / "index"
BATCH = 32


def main():
    t0 = time.perf_counter()
    chunks, sha = read_chunks(CHUNKS)
    model = load_embedder()
    # encode() sorts by length so each batch pads little, and returns rows in chunk order.
    texts = [passage_text(c) for c in chunks]
    emb = model.encode(texts, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=True).astype(np.float32)
    assert emb.shape == (len(chunks), EMBED_DIM), emb.shape
    INDEX.mkdir(parents=True, exist_ok=True)
    np.save(INDEX / "embeddings.npy", emb)
    import torch
    meta = {
        "chunk_count": len(chunks),
        "chunks_sha256": sha,
        "chunk_ids_sha256": ids_sha256([c["chunk_id"] for c in chunks]),
        "embed_model": EMBED_MODEL,
        "embed_revision": EMBED_REVISION,
        "dim": EMBED_DIM,
        "max_seq_length": MAX_SEQ_LENGTH,
        "normalized": True,
        "passage_text": "title + section + symbols + text",
        "embeddings_sha256": hashlib.sha256((INDEX / "embeddings.npy").read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                     "transformers": version("transformers"),
                     "sentence-transformers": version("sentence-transformers"),
                     "rank-bm25": version("rank-bm25")},
        "torch_threads": torch.get_num_threads(),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_seconds": round(time.perf_counter() - t0, 1),
    }
    (INDEX / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(chunks)} x {EMBED_DIM} embeddings to {INDEX.relative_to(ROOT)} "
          f"in {meta['build_seconds']} s; embeddings sha256 {meta['embeddings_sha256']}")


if __name__ == "__main__":
    main()
