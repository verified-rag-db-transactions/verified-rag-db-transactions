# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A6: prepare the chunks, models and index the app needs. A container runs it on every start,
before the app.

Each step checks its output first and only does work when the output is missing or out of date,
so a second run does nothing:
  1. raw     data/raw/ is the committed snapshot and is never fetched here: check_raw.py and
             check_stackexchange.py must pass, else exit 1.
  2. chunks  build the chunks into a temp file (about 6 s), run check_chunks.py on it, and write
             <data dir>/chunks/chunks.jsonl only if it is missing or differs.
  3. models  the embedder and the reranker that RERANK_MODEL selects (default MiniLM,
             BAAI/bge-reranker-base, or "none") must load from the Hugging Face cache at their
             pinned revisions; a model that is not there is downloaded. HF_HOME sets the cache.
  4. index   hybrid_retriever.load_index must accept <data dir>/index/ for these chunks; if it is
             missing, stale (StaleIndexError) or unreadable, build_index.py rebuilds it (about 40 min
             on CPU).

The data dir is --data-dir, else $DATA_DIR, else data/ in the repository. It holds chunks/ and
index/, the layout HybridRetriever.from_file expects. data/raw/ always comes from the repository.
CHUNKS_PATH (the app's setting) must be <data dir>/chunks/chunks.jsonl if it is set, and must be set
if the data dir is not the repository's data/, else exit 1: the app would read other chunks (its
default is data/chunks/chunks.jsonl in the repository) and look for the index next to them.

Exit status: 0 ready, 1 failed (the last line is "prepare_data: FAILED: <reason>" on stderr), and
with --check-only 2 if a step would do work.

Usage: python corpus/prepare_data.py [--data-dir DIR] [--check-only]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE

import build_index
import hybrid_retriever as hr
from build_chunks import write_chunks
from common import RAW, ROOT

HERE = Path(__file__).resolve().parent
BUILD_NOTE = "up to about 40 min on CPU (1,896 s for 10,559 chunks on 4 threads)"


class Failed(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):   # exit 1 with the FAILED line, not argparse's exit 2 (the --check-only code)
        raise Failed(f"bad arguments: {message}")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_check(script, *args, passed):
    """Run a check script of this directory. Returns "<script>: <its last line>" if it exits 0 and its
    last line is `passed`; else Failed with its exception message."""
    p = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], capture_output=True, text=True)
    if p.returncode:
        err = p.stderr.strip().splitlines()
        starts = [i for i, s in enumerate(err) if re.match(r"[A-Za-z_][\w.]*(Error|Exception)\b", s)]
        reason = " ".join(s.strip() for s in err[starts[-1]:][:20]) if starts else f"exit {p.returncode}"
        raise Failed(f"corpus/{script} failed: {reason}")
    last = (p.stdout.strip().splitlines() or [""])[-1]
    if last != passed:
        raise Failed(f"corpus/{script} exited 0 but its last line is {last!r}, not {passed!r}")
    return f"{script}: {last}"


def step_raw():
    if not RAW.is_dir():
        raise Failed(f"{RAW} is missing. data/raw/ is the committed snapshot of the sources: copy the whole "
                     "repository into the image and mount volumes elsewhere (DATA_DIR), not over data/")
    try:
        done = [run_check("check_raw.py", passed="check_raw passed"),
                run_check("check_stackexchange.py", passed="OK")]
    except Failed as e:
        raise Failed(f"data/raw/ differs from the committed snapshot: {e}. Restore it from the repository "
                     "(git checkout -- data/raw); it is never re-fetched at run time") from None
    return "ok", "; ".join(done)


def step_chunks(chunks_path, tmp, check_only):
    """Returns (status, detail, the chunks file the index must match)."""
    fresh = tmp / "chunks.jsonl"
    n = sum(write_chunks(fresh).values())
    checked = run_check("check_chunks.py", fresh, passed="check_chunks passed")
    new = file_sha256(fresh)
    if chunks_path.exists():
        old = file_sha256(chunks_path)
        if old == new:
            return "skipped", f"{chunks_path} is current ({n} chunks, sha256 {new[:12]}); {checked}", chunks_path
        action, detail = "replace", f"{chunks_path}: sha256 {old[:12]} -> {new[:12]} ({n} chunks)"
    else:
        action, detail = "build", f"{chunks_path} ({n} chunks, sha256 {new[:12]})"
    detail += f"; {checked}"
    if check_only:
        return f"would {action} chunks", detail, fresh
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    partial = chunks_path.with_name(chunks_path.name + ".partial")
    shutil.copyfile(fresh, partial)
    os.replace(partial, chunks_path)   # atomic: a reader sees the old file or the new one
    assert file_sha256(chunks_path) == new
    return ("replaced" if action == "replace" else "built") + " chunks", detail, chunks_path


def first_line(e):
    return (str(e).strip().splitlines() or [""])[0]


def reranker_name():
    name = os.environ.get("RERANK_MODEL") or hr.DEFAULT_RERANKER   # same rule as HybridRetriever
    if name != "none" and name not in hr.RERANKERS:
        raise Failed(f"RERANK_MODEL={name!r} has no pinned revision; use one of {sorted(hr.RERANKERS)} or 'none'")
    return name


def step_models(check_only):
    # Load each model the way the app does (same class, so the same files), first from the cache only.
    from sentence_transformers import CrossEncoder, SentenceTransformer
    name = reranker_name()
    specs = [(SentenceTransformer, hr.EMBED_MODEL, hr.EMBED_REVISION)]
    if name != "none":
        specs.append((CrossEncoder, name, hr.RERANKERS[name]))
    parts, todo = [], False
    for cls, repo, rev in specs:
        tag = f"{repo}@{rev[:7]}"
        snapshot = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
        try:
            cls(repo, revision=rev, device="cpu", local_files_only=True)
            parts.append(f"{tag} present")
            continue
        except Exception as e:
            # no snapshot dir: not in the cache; a snapshot dir that does not load: incomplete or broken
            where = "is in the Hugging Face cache but failed to load" if snapshot.is_dir() else \
                "is not in the Hugging Face cache"
            local_error = f"{type(e).__name__}: {first_line(e)}"
        todo = True
        if check_only:
            parts.append(f"{tag} in the cache but failed to load ({local_error}), would download the missing files"
                         if snapshot.is_dir() else f"{tag} not in the cache, would download")
            continue
        t = time.perf_counter()
        try:
            cls(repo, revision=rev, device="cpu")
        except Exception as e:
            raise Failed(f"{tag} {where} {HF_HUB_CACHE} ({local_error}) and the download failed: "
                         f"{type(e).__name__}: {first_line(e)}") from None
        parts.append(f"downloaded {tag} in {time.perf_counter() - t:.1f} s")
    if name == "none":
        parts.append("no reranker (RERANK_MODEL=none)")
    status = "skipped" if not todo else "would download" if check_only else "downloaded"
    return status, "; ".join(parts) + f" (cache {HF_HUB_CACHE})"


def meta_not_object(index_dir):
    """True if meta.json parses but is not a JSON object (load_index would fail on it with AttributeError).
    A missing or unparsable meta.json is left to load_index (FileNotFoundError, ValueError)."""
    try:
        return not isinstance(json.loads((Path(index_dir) / "meta.json").read_text(encoding="utf-8")), dict)
    except (OSError, ValueError):
        return False


def step_index(chunks_path, index_dir, check_only):
    try:
        if meta_not_object(index_dir):
            raise hr.StaleIndexError("meta.json is not a JSON object")
        chunks, _, _ = hr.load_index(chunks_path, index_dir)
        return "skipped", f"{index_dir} matches the chunks ({len(chunks)} rows)"
    except FileNotFoundError as e:
        verb, reason = "build", f"missing ({e})"
    except (hr.StaleIndexError, ValueError) as e:   # ValueError: unparsable meta.json or embeddings.npy
        verb, reason = "rebuild", f"{type(e).__name__}: {first_line(e)}"
    if check_only:
        return f"would {verb} index", f"{index_dir}: {reason}"
    n = sum(1 for line in open(chunks_path, encoding="utf-8") if line.strip())
    print(f"[index] {verb}ing index {index_dir}: {reason}. build_index.py embeds {n} chunks with "
          f"{hr.EMBED_MODEL}, {BUILD_NOTE}; later starts skip this step while {index_dir} is kept", flush=True)
    build_index.main(chunks_path, index_dir)
    try:
        chunks, _, _ = hr.load_index(chunks_path, index_dir)
    except (FileNotFoundError, hr.StaleIndexError, ValueError) as e:
        raise Failed(f"the index that build_index.py wrote is refused: {e}") from None
    return ("built" if verb == "build" else "rebuilt") + " index", f"{index_dir} ({len(chunks)} rows)"


def main(argv=None):
    try:
        return run(argv)
    except Failed as e:
        reason = str(e)
    except Exception as e:   # a bug or an unexpected error: keep the traceback, end with the FAILED line
        sys.stdout.flush()
        traceback.print_exc()
        reason = f"unexpected {type(e).__name__}: {first_line(e)}"
    sys.stdout.flush()
    print(f"prepare_data: FAILED: {reason}", file=sys.stderr)
    return 1


def run(argv):
    t0 = time.perf_counter()
    pending = []
    ap = Parser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", help="dir for chunks/ and index/ (default $DATA_DIR, else data/ in the repo)")
    ap.add_argument("--check-only", action="store_true", help="report what would be done, change nothing")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir or os.environ.get("DATA_DIR") or ROOT / "data").resolve()
    chunks_path, index_dir = data_dir / "chunks" / "chunks.jsonl", data_dir / "index"
    if data_dir == RAW or RAW in data_dir.parents:
        raise Failed(f"the data dir {data_dir} is inside {RAW}, the frozen snapshot; use another directory")
    app_chunks = os.environ.get("CHUNKS_PATH")
    if app_chunks and Path(app_chunks).resolve() != chunks_path:
        raise Failed(f"CHUNKS_PATH={Path(app_chunks).resolve()} is not {chunks_path}: the app would read other "
                     "chunks than this script prepares; set CHUNKS_PATH to $DATA_DIR/chunks/chunks.jsonl")
    if not app_chunks and data_dir != (ROOT / "data").resolve():
        raise Failed(f"the data dir {data_dir} is not {(ROOT / 'data').resolve()}, so CHUNKS_PATH must be set to "
                     f"{chunks_path}: without it the app reads {ROOT / 'data' / 'chunks' / 'chunks.jsonl'}")
    print(f"prepare_data: data dir {data_dir}, raw {RAW}, HF cache {HF_HUB_CACHE}, "
          f"RERANK_MODEL {reranker_name()}" + (", check only" if args.check_only else ""), flush=True)
    with tempfile.TemporaryDirectory(prefix="prepare_data-") as tmp:
        for step in ("raw", "chunks", "models", "index"):
            t = time.perf_counter()
            if step == "raw":
                status, detail = step_raw()
            elif step == "chunks":
                status, detail, index_chunks = step_chunks(chunks_path, Path(tmp), args.check_only)
            elif step == "models":
                status, detail = step_models(args.check_only)
            else:
                status, detail = step_index(index_chunks, index_dir, args.check_only)
            if status.startswith("would"):
                pending.append(step)
            print(f"[{step}] {status}: {detail} ({time.perf_counter() - t:.1f} s)", flush=True)
    took = time.perf_counter() - t0
    if not args.check_only:
        print(f"prepare_data: ready in {took:.1f} s")
        return 0
    if pending:
        print(f"prepare_data: would do work in {', '.join(pending)} (check only, nothing changed; {took:.1f} s)")
        return 2
    print(f"prepare_data: nothing to do (check only, {took:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
