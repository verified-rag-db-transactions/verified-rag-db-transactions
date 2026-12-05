# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A5: embed every chunk in data/chunks/chunks.jsonl with bge-base-en-v1.5, written to data/index/.

The passage text is the title, section and symbols followed by the chunk text (the same
text BM25 indexes). Embeddings are L2-normalized float32 rows in chunk order
(embeddings.npy). meta.json records the chunks file sha256 and chunk id hash, the sha256 of
embeddings.npy, and format_sha256 (every passage text as embedded plus the query instruction),
so the retriever can refuse a stale index; also the model id and pinned revision, the
dimension, the versions of Python and of every library in LIBS (all pinned in
requirements.txt), and the build time.

Usage: python corpus/build_index.py   (corpus/prepare_data.py calls main() with other paths)
"""
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from build_chunks import OUT as CHUNKS
from common import ROOT
from hybrid_retriever import (EMBED_DIM, EMBED_MODEL, EMBED_REVISION, MAX_SEQ_LENGTH, QUERY_INSTRUCTION,
                              format_sha256, ids_sha256, load_embedder, passage_text, read_chunks)

INDEX = ROOT / "data" / "index"
BATCH = 32
# Libraries whose version can change the index or a search; all pinned in requirements.txt and
# recorded in meta.json (check_index.py compares the three).
LIBS = ("numpy", "torch", "transformers", "sentence-transformers", "tokenizers", "huggingface-hub",
        "safetensors", "scipy", "scikit-learn", "rank-bm25")


def library_versions():
    return {"python": platform.python_version(), **{lib: version(lib) for lib in LIBS}}


def main(chunks_path=CHUNKS, index_dir=INDEX):
    t0 = time.perf_counter()
    index_dir = Path(index_dir)
    chunks, sha = read_chunks(chunks_path)
    model = load_embedder()
    # encode() sorts by length so each batch pads little, and returns rows in chunk order.
    texts = [passage_text(c) for c in chunks]
    emb = model.encode(texts, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=True).astype(np.float32)
    assert emb.shape == (len(chunks), EMBED_DIM), emb.shape
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "embeddings.npy", emb)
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
        "query_instruction": QUERY_INSTRUCTION,
        "format_sha256": format_sha256(chunks),
        "embeddings_sha256": hashlib.sha256((index_dir / "embeddings.npy").read_bytes()).hexdigest(),
        "versions": library_versions(),
        "torch_threads": torch.get_num_threads(),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_seconds": round(time.perf_counter() - t0, 1),
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    shown = index_dir.relative_to(ROOT) if index_dir.is_relative_to(ROOT) else index_dir
    print(f"wrote {len(chunks)} x {EMBED_DIM} embeddings to {shown} "
          f"in {meta['build_seconds']} s; embeddings sha256 {meta['embeddings_sha256']}")


if __name__ == "__main__":
    main()
