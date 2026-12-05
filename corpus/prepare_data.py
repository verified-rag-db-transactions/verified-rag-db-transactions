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
             missing, stale (StaleIndexError) or unreadable, it is downloaded when an index URL is
             set (below), else or if the download fails or is refused, build_index.py rebuilds it
             (about 40 min on CPU).

Index download (optional, only when the local index is missing or refused): INDEX_URL (or
--index-url) is a base URL that serves meta.json and embeddings.npy; INDEX_META_URL and
INDEX_EMBEDDINGS_URL give the two URLs instead (GitHub release asset API URLs). Every URL, and
every redirect target, must be https (plain http only to localhost; a redirect never goes from https
to http). INDEX_TOKEN, if set, has its
ends stripped, must then be printable ASCII without whitespace, is removed from the environment
before any step (no child process gets it), is sent as "Authorization: Bearer <token>" only to
those URLs, never to a redirect target, and is never printed (every message and traceback is
redacted, raw and escaped forms). INDEX_META_SHA256, if set, pins the sha256 of meta.json. Every
request sends "Accept: application/octet-stream". The files go to a temp dir, load_index must
accept them for these chunks (embeddings_sha256 included), and then they replace
<data dir>/index/ one file at a time
with os.replace (embeddings.npy, then meta.json; a reader that sees one new and one old file gets
StaleIndexError from the embeddings_sha256 check, never a mixed index). A failed or refused
download is logged and build_index.py runs, unless INDEX_DOWNLOAD_ONLY=1 (or
--index-download-only): then the script exits 1 instead of building (also when no URL is set).

The data dir is --data-dir, else $DATA_DIR, else data/ in the repository. It holds chunks/ and
index/, the layout HybridRetriever.from_file expects. data/raw/ always comes from the repository.
CHUNKS_PATH (the app's setting) must be <data dir>/chunks/chunks.jsonl if it is set, and must be set
if the data dir is not the repository's data/, else exit 1: the app would read other chunks (its
default is data/chunks/chunks.jsonl in the repository) and look for the index next to them.

Exit status: 0 ready, 1 failed (the last line is "prepare_data: FAILED: <reason>" on stderr), and
with --check-only 2 if a step would do work.

Usage: python corpus/prepare_data.py [--data-dir DIR] [--check-only] [--index-url URL] [--index-download-only]
"""
import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE

import build_index
import hybrid_retriever as hr
from build_chunks import write_chunks
from common import RAW, ROOT

HERE = Path(__file__).resolve().parent
BUILD_NOTE = "up to about 40 min on CPU (1,896 s for 10,559 chunks on 4 threads)"
INDEX_FILES = ("embeddings.npy", "meta.json")   # replaced in this order
META_MAX_BYTES = 1 << 20
DOWNLOAD_TIMEOUT = 60   # seconds without data before a request fails
LOOPBACK = ("localhost", "127.0.0.1", "::1")
SECRETS = []   # INDEX_TOKEN as given and stripped; redact() removes them from every message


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


class DownloadError(Exception):
    pass


def take_token():
    """INDEX_TOKEN with its ends stripped (a secret file often ends with a newline), removed from
    os.environ so that no child process (check scripts, model loaders) gets it. Failed, without
    showing it, if whitespace or a control character is left: http.client would refuse the header
    with an error that quotes it."""
    raw = os.environ.pop("INDEX_TOKEN", "")
    token = raw.strip()
    SECRETS.extend(t for t in (raw, token) if t and t not in SECRETS)
    if token and not all("!" <= c <= "~" for c in token):
        raise Failed("INDEX_TOKEN contains whitespace or a control character after the ends are stripped; "
                     "it is not shown (a token is printable ASCII)")
    return token


def redact(text):
    """text without any INDEX_TOKEN: raw, as Python or JSON would escape it, URL-quoted, or any
    whitespace-separated part of 8 or more characters."""
    forms = set()
    for t in SECRETS:
        forms |= {t, repr(t)[1:-1], repr(t.encode())[2:-1], json.dumps(t)[1:-1], urllib.parse.quote(t, safe="")}
        forms |= {part for part in t.split() if len(part) >= 8}
    for form in sorted(forms - {""}, key=len, reverse=True):
        text = text.replace(form, "<INDEX_TOKEN>")
    return text


def url_allowed(u):
    """https, or plain http to localhost (for a local server)."""
    return u.scheme == "https" or (u.scheme == "http" and u.hostname in LOOPBACK)


def shown_url(u):
    """A split URL without user info and query (a signed URL carries its credentials in the query)."""
    return urllib.parse.urlunsplit((u.scheme, u.netloc.rpartition("@")[2], u.path, "", ""))


class HttpsRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to https, or to plain http on localhost from a plain-http localhost URL
    (an https URL is never downgraded to http, not even to localhost)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urllib.parse.urlsplit(newurl)
        if not url_allowed(u):
            raise urllib.error.URLError(f"redirect to {shown_url(u)} refused: not https (plain http only to localhost)")
        if u.scheme != "https" and urllib.parse.urlsplit(req.full_url).scheme == "https":
            raise urllib.error.URLError(f"redirect to {shown_url(u)} refused: https is not downgraded to http")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(HttpsRedirects)   # keeps the proxy handler (HTTPS_PROXY, NO_PROXY)


class IndexSource:
    """Where to download the index from: the two URLs, an optional bearer token, and whether a failed
    download ends the run instead of building. Its text forms never contain the token."""

    def __init__(self, meta_url, embeddings_url, token, download_only, meta_sha256):
        self.urls = {"meta.json": meta_url, "embeddings.npy": embeddings_url} if meta_url else {}
        self.token = token
        self.download_only = download_only
        self.meta_sha256 = meta_sha256

    @property
    def host(self):
        hosts = sorted({urllib.parse.urlsplit(u).netloc.rpartition("@")[2] for u in self.urls.values()})
        return ", ".join(hosts)

    def shown(self, name):
        return shown_url(urllib.parse.urlsplit(self.urls[name]))


def index_source(args, token=None):
    """IndexSource from the arguments, the environment and the token from take_token() (called here
    if token is None), or Failed for a bad setting."""
    if token is None:
        token = take_token()
    env = os.environ
    base = args.index_url or env.get("INDEX_URL") or ""
    meta_url, emb_url = env.get("INDEX_META_URL") or "", env.get("INDEX_EMBEDDINGS_URL") or ""
    only = env.get("INDEX_DOWNLOAD_ONLY", "")
    if only not in ("", "0", "1"):
        raise Failed(f"INDEX_DOWNLOAD_ONLY must be 1 or 0, not {redact(repr(only))}")
    pin = (env.get("INDEX_META_SHA256") or "").strip().lower()
    if pin and not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise Failed("INDEX_META_SHA256 must be 64 hex digits (the sha256 of meta.json)")
    download_only = args.index_download_only or only == "1"
    if base and (meta_url or emb_url):
        raise Failed("set either INDEX_URL (or --index-url) or INDEX_META_URL and INDEX_EMBEDDINGS_URL, not both")
    if bool(meta_url) != bool(emb_url):
        raise Failed("INDEX_META_URL and INDEX_EMBEDDINGS_URL must be set together")
    if base:
        meta_url, emb_url = (base.rstrip("/") + "/" + name for name in ("meta.json", "embeddings.npy"))
    source = IndexSource(meta_url, emb_url, token, download_only, pin)
    for name, url in source.urls.items():
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise Failed(f"the {name} URL must be an http:// or https:// URL, not {redact(repr(shown_url(u)))}")
        if not url_allowed(u):
            raise Failed(f"the {name} URL must be https (plain http only to localhost), not {shown_url(u)}")
    return source


def fetch(source, name, dest, max_bytes):
    """Download one file to dest. The token goes in an unredirected header, so urllib does not send it
    on to a redirect target (GitHub redirects an asset to a signed storage URL that refuses it)."""
    req = urllib.request.Request(source.urls[name], headers={"Accept": "application/octet-stream",
                                                             "User-Agent": "prepare_data"})
    if source.token:
        req.add_unredirected_header("Authorization", f"Bearer {source.token}")
    size = 0
    with OPENER.open(req, timeout=DOWNLOAD_TIMEOUT) as r, open(dest, "wb") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            size += len(block)
            if size > max_bytes:
                raise ValueError(f"{source.shown(name)} is larger than {max_bytes} bytes")
            f.write(block)
    return size


def download_index(source, chunks_path, index_dir, tmp):
    """Download, verify against the chunks, then replace index_dir's files. Returns a detail string;
    raises DownloadError with the reason (token removed) if the download fails or is refused."""
    t = time.perf_counter()
    got = Path(tmp) / "index-download"
    shutil.rmtree(got, ignore_errors=True)
    got.mkdir()
    try:
        fetch(source, "meta.json", got / "meta.json", META_MAX_BYTES)
        meta_sha = file_sha256(got / "meta.json")
        if source.meta_sha256 and meta_sha != source.meta_sha256:
            raise hr.StaleIndexError(f"meta.json sha256 {meta_sha[:12]} is not INDEX_META_SHA256 "
                                     f"{source.meta_sha256[:12]}")
        meta = json.loads((got / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise hr.StaleIndexError("meta.json is not a JSON object")
        want = file_sha256(chunks_path)
        if meta.get("chunks_sha256") != want:   # refuse before fetching 32 MB of embeddings for other chunks
            raise hr.StaleIndexError(f"meta.json is for chunks {str(meta.get('chunks_sha256'))[:12]}, not {want[:12]}")
        n = sum(1 for line in open(chunks_path, encoding="utf-8") if line.strip())   # the local count, not meta's
        cap = n * hr.EMBED_DIM * 4 + (64 << 10)
        size = fetch(source, "embeddings.npy", got / "embeddings.npy", cap)
        chunks, _, meta = hr.load_index(chunks_path, got)
    except (OSError, http.client.HTTPException, ValueError, hr.StaleIndexError) as e:
        # OSError includes URLError, HTTPError and timeouts; HTTPException a cut-off response;
        # ValueError bad JSON, bad UTF-8 and a bad .npy
        raise DownloadError(redact(f"{type(e).__name__}: {first_line(e)}")) from None
    index_dir.mkdir(parents=True, exist_ok=True)
    for name in INDEX_FILES:
        partial = index_dir / (name + ".partial")
        shutil.copyfile(got / name, partial)
        os.replace(partial, index_dir / name)
    shutil.rmtree(got)
    try:
        hr.load_index(chunks_path, index_dir)
    except (FileNotFoundError, hr.StaleIndexError, ValueError) as e:
        raise Failed(f"the downloaded index was verified but {index_dir} is refused after the move: {e}") from None
    pinned = ", pinned by INDEX_META_SHA256" if source.meta_sha256 else ""
    return (f"from {source.host} ({source.shown('meta.json')}, {source.shown('embeddings.npy')}): "
            f"verified{pinned}, {len(chunks)} rows, meta.json sha256 {meta_sha[:12]}, embeddings.npy {size} bytes, "
            f"sha256 {meta['embeddings_sha256'][:12]}, {time.perf_counter() - t:.1f} s")


def step_index(chunks_path, index_dir, check_only, source, tmp):
    try:
        if meta_not_object(index_dir):
            raise hr.StaleIndexError("meta.json is not a JSON object")
        chunks, _, _ = hr.load_index(chunks_path, index_dir)
        return "skipped", f"{index_dir} matches the chunks ({len(chunks)} rows)"
    except FileNotFoundError as e:
        verb, reason = "build", f"missing ({e})"
    except (hr.StaleIndexError, ValueError) as e:   # ValueError: unparsable meta.json or embeddings.npy
        verb, reason = "rebuild", f"{type(e).__name__}: {first_line(e)}"
    forbid = "INDEX_DOWNLOAD_ONLY=1 forbids building it here"
    if check_only:
        if source.urls:
            then = "exit 1 if the download fails (INDEX_DOWNLOAD_ONLY=1)" if source.download_only else \
                "build it if the download fails"
            return "would download index", f"from {source.host}: {index_dir}: {reason}; would {then}"
        if source.download_only:
            return "would fail", f"{index_dir}: {reason}; no index URL is set and {forbid}"
        return f"would {verb} index", f"{index_dir}: {reason}"
    failed = ""
    if source.urls:
        print(f"[index] downloading the index from {source.host}: {index_dir}: {reason}", flush=True)
        try:
            return "downloaded index", f"{download_index(source, chunks_path, index_dir, tmp)}; was {reason}"
        except DownloadError as e:
            failed = f"download from {source.host} failed: {e}"
        if source.download_only:
            raise Failed(f"the index {index_dir} cannot be used ({reason}) and the {failed}; {forbid}")
        print(f"[index] index {failed}; building it instead", flush=True)
    elif source.download_only:
        raise Failed(f"the index {index_dir} cannot be used ({reason}); no index URL is set (INDEX_URL, or "
                     f"INDEX_META_URL and INDEX_EMBEDDINGS_URL) and {forbid}")
    n = sum(1 for line in open(chunks_path, encoding="utf-8") if line.strip())
    print(f"[index] {verb}ing index {index_dir}: {reason}. build_index.py embeds {n} chunks with "
          f"{hr.EMBED_MODEL}, {BUILD_NOTE}; later starts skip this step while {index_dir} is kept", flush=True)
    build_index.main(chunks_path, index_dir)
    try:
        chunks, _, _ = hr.load_index(chunks_path, index_dir)
    except (FileNotFoundError, hr.StaleIndexError, ValueError) as e:
        raise Failed(f"the index that build_index.py wrote is refused: {e}") from None
    detail = f"{index_dir} ({len(chunks)} rows)" + (f"; the index {failed}" if failed else "")
    return ("built" if verb == "build" else "rebuilt") + " index", detail


def main(argv=None):
    try:
        return run(argv)
    except Failed as e:
        reason = str(e)
    except Exception as e:   # a bug or an unexpected error: keep the traceback, end with the FAILED line
        sys.stdout.flush()
        sys.stderr.write(redact(traceback.format_exc()))   # the traceback, without INDEX_TOKEN
        reason = f"unexpected {type(e).__name__}: {first_line(e)}"
    sys.stdout.flush()
    print(f"prepare_data: FAILED: {redact(reason)}", file=sys.stderr)
    return 1


def run(argv):
    t0 = time.perf_counter()
    pending = []
    token = take_token()   # first, so that no step or child process sees INDEX_TOKEN
    ap = Parser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", help="dir for chunks/ and index/ (default $DATA_DIR, else data/ in the repo)")
    ap.add_argument("--check-only", action="store_true", help="report what would be done, change nothing")
    ap.add_argument("--index-url", help="base URL of meta.json and embeddings.npy to download a missing or "
                                        "refused index from (default $INDEX_URL)")
    ap.add_argument("--index-download-only", action="store_true",
                    help="exit 1 instead of building the index if it cannot be downloaded ($INDEX_DOWNLOAD_ONLY=1)")
    args = ap.parse_args(argv)
    source = index_source(args, token)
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
          f"RERANK_MODEL {reranker_name()}" + (f", index URL host {source.host}" if source.urls else "")
          + (", index download only" if source.download_only else "")
          + (", check only" if args.check_only else ""), flush=True)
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
                status, detail = step_index(index_chunks, index_dir, args.check_only, source, tmp)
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
