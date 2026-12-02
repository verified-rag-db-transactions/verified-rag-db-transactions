# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Check corpus/prepare_data.py (A6) without building the index.

Every run goes through a wrapper that replaces build_index.main with a stub. By default the
stub fails the run, so no case can start the 38-minute build by mistake; in the index cases it
prints its arguments and copies the valid data/index/ into place. Cases that change files use
temp copies. Every run except the download case sets HF_HUB_OFFLINE=1, so a model missing from
the cache fails instead of downloading.

  a  current data: every step skipped, exit 0, no file under data/ and in the HF cache changes
     (also with --check-only, and on a second run); the "passed" lines are the checks' own output
  b  chunks missing (DATA_DIR) or altered (--data-dir): rebuilt with the same sha256, index accepted
  c  index meta stale, truncated, not a JSON object, or index missing: --check-only reports "would
     rebuild index" / "would build index" and exits 2 with nothing changed; the real run calls
     build_index once with the data dir paths and then accepts the index; a build_index that
     raises ends with a traceback and the FAILED line
  d  data/raw altered in a temp repo copy (doc byte, code byte, answers.jsonl byte, extra file,
     missing answers, missing directory), a write_chunks that drops a chunk (check_chunks.py
     fails, the data dir's chunks stay as they were), a data dir inside data/raw, CHUNKS_PATH
     unset or elsewhere while the data dir is not the repository's data/, bad arguments:
     exit 1 with the reason, nothing written
  e  models: present -> no download (case a runs offline, cache unchanged); empty HF_HOME ->
     --check-only reports "not in the cache, would download", the real offline run fails clearly;
     a snapshot without weights -> "in the cache but failed to load"; RERANK_MODEL
     none / bge-reranker-base / unknown; the missing reranker is downloaded into a temp HF_HOME
     at its pinned revision, byte-identical to the local cache (needs network; --no-network
     skips this one case and says so)
  f  index download (INDEX_URL, --index-url, INDEX_META_URL + INDEX_EMBEDDINGS_URL, INDEX_TOKEN,
     INDEX_DOWNLOAD_ONLY) from a local http.server that serves copies of data/index/ in a temp dir:
     index missing or refused + good URL -> downloaded, verified, byte-identical to data/index/, build
     stub not called, no temp file left; a second run makes no request; --check-only reports "would
     download index from <host>" and makes no request; altered meta, truncated embeddings, meta for
     other chunks (embeddings.npy then never requested), meta without embeddings_sha256, 404 and
     connection refused -> the reason is logged and the build stub runs once; INDEX_DOWNLOAD_ONLY=1
     with a bad download or without a URL -> exit 1 with the FAILED line, build stub not called, the
     index dir unchanged; a server that requires "Authorization: Bearer <token>" (401 without it or
     with a wrong one); GitHub-like asset URLs that need "Accept: application/octet-stream" and
     redirect to a path that rejects any Authorization header (the token must not follow the
     redirect); a redirect to plain http on another host is refused, and the redirect handler (called
     directly) refuses https -> http also to localhost; INDEX_META_SHA256 pins
     meta.json (right pin -> downloaded, wrong pin -> refused); a token with a trailing "\n" or
     "\r\n" is stripped and works; a token with whitespace inside, bad settings -> exit 1 before
     any step; no part of the token, raw or escaped, appears in the output, also not in a
     traceback; INDEX_TOKEN is removed from the environment before any step (the build stub
     reports it), so child processes never get it

Every exit 1 must end with a "prepare_data: FAILED: <reason>" line.

Usage: python corpus/check_prepare.py [--no-network]
"""
import hashlib
import http.server
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE

import hybrid_retriever as hr
import prepare_data   # the redirect handler, called directly in case f10

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
NETWORK = "--no-network" not in sys.argv[1:]
EMB = f"{re.escape(hr.EMBED_MODEL)}@{hr.EMBED_REVISION[:7]}"
MINI = f"{re.escape(hr.DEFAULT_RERANKER)}@{hr.RERANKERS[hr.DEFAULT_RERANKER][:7]}"
BGE_RR = "BAAI/bge-reranker-base"
STUB = r"^STUB build_index"

# Runs prepare_data.main from the given corpus dir with build_index.main replaced by a stub.
WRAPPER = r"""
import os, shutil, sys
sys.path.insert(0, sys.argv[1])
import build_index, prepare_data

def stub(chunks_path, index_dir):
    print(f"STUB build_index chunks={chunks_path} index={index_dir}", flush=True)
    if "INDEX_TOKEN" in os.environ:
        print("STUB env INDEX_TOKEN is set", flush=True)
    why = os.environ.get("STUB_INDEX_RAISE")
    if why:
        raise RuntimeError("stub build failed" + ("" if why == "1" else ": " + why))
    src = os.environ.get("STUB_INDEX_FROM")
    if not src:
        raise SystemExit("check_prepare: build_index was called, but this case must not build the index")
    os.makedirs(index_dir, exist_ok=True)
    for name in ("embeddings.npy", "meta.json"):
        shutil.copyfile(os.path.join(src, name), os.path.join(index_dir, name))

build_index.main = stub
sys.exit(prepare_data.main(sys.argv[2:]))
"""


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def state(root, hash_files=True):
    """{relative path: (size, mtime_ns, sha256)} of every file under root."""
    root = Path(root)
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns,
                                              sha256(p) if hash_files else None)
            for p in sorted(root.rglob("*")) if p.is_file()}


def diff(before, after):
    keys = sorted(set(before) | set(after))
    return [k for k in keys if before.get(k) != after.get(k)][:10]


def run(root, *args, **env):
    """Exit code and output (stdout, then stderr). With a data dir outside the repository's data/,
    CHUNKS_PATH is set to match it unless the case passes CHUNKS_PATH (None: unset)."""
    e = {k: v for k, v in os.environ.items()
         if k not in ("DATA_DIR", "CHUNKS_PATH", "RERANK_MODEL", "STUB_INDEX_FROM", "STUB_INDEX_RAISE")
         and not k.startswith("INDEX_")}
    e["HF_HUB_OFFLINE"] = "1"
    for k in ("NO_PROXY", "no_proxy"):   # the test server on 127.0.0.1 is reached directly, not through a proxy
        e[k] = ",".join(filter(None, ["127.0.0.1,localhost", os.environ.get(k)]))
    data_dir = env.get("DATA_DIR") or (args[args.index("--data-dir") + 1] if "--data-dir" in args else None)
    if data_dir is not None and "CHUNKS_PATH" not in env:
        e["CHUNKS_PATH"] = str(Path(data_dir) / "chunks" / "chunks.jsonl")
    for k, v in env.items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = str(v)
    p = subprocess.run([sys.executable, "-c", WRAPPER, str(root / "corpus"), *map(str, args)],
                       env=e, cwd=TMP, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def line(step, status, rest=""):
    """One step line of the summary: [step] status: detail (t s)."""
    return rf"^\[{step}\] {status}: .*{rest}.*\(\d+\.\d s\)$"


def expect(case, result, rc, *patterns, absent=()):
    code, out = result
    problems = [f"exit {code}, expected {rc}"] if code != rc else []
    problems += [f"no line matches {p!r}" for p in patterns if not re.search(p, out, re.M)]
    problems += [f"a line matches {p!r}" for p in absent if re.search(p, out, re.M)]
    if code == 1 and not (out.strip().splitlines() or [""])[-1].startswith("prepare_data: FAILED: "):
        problems.append("exit 1 without a final 'prepare_data: FAILED: ' line")
    assert not problems, f"case {case}: " + "; ".join(problems) + "\n--- output (tail) ---\n" + out[-5000:]
    print(f"case {case}: ok")
    return out


# appended to a copy of build_chunks.py: write_chunks then drops the first code chunk
BROKEN_WRITE_CHUNKS = '''

_write_chunks = write_chunks


def write_chunks(path):
    counts = _write_chunks(path)
    lines = path.read_text(encoding="utf-8").split("\\n")
    del lines[next(i for i, s in enumerate(lines) if '"source_type": "code"' in s)]
    path.write_text("\\n".join(lines), encoding="utf-8", newline="\\n")
    return counts
'''


def flip_letter(p):
    """Change one letter of the file in place, keeping its size."""
    data = bytearray(p.read_bytes())
    i = next(i for i in range(200, len(data)) if 97 <= data[i] <= 122)
    data[i] -= 32
    p.write_bytes(bytes(data))


# ---- f: a local server for the index download ----
TOKEN = "tok-" + secrets.token_hex(16)        # INDEX_TOKEN; must never appear in the output
WRONG_TOKEN = "tok-" + secrets.token_hex(16)
TAB_TOKEN = f"tok-{secrets.token_hex(8)}\t{secrets.token_hex(8)}"         # refused: whitespace inside
SPACE_TOKEN = f"tok-{secrets.token_hex(8)} {secrets.token_hex(8)}\n"
CR_TOKEN = f"tok-{secrets.token_hex(8)}\r\n{secrets.token_hex(8)}"
REQUESTS = []                                  # (path, Authorization, Accept) of every request the server got
ASSETS = {"1": "meta.json", "2": "embeddings.npy"}


class IndexServer(http.server.SimpleHTTPRequestHandler):
    """Serves SRV. /auth/ and /api/ need "Authorization: Bearer TOKEN" (else 401). /api/assets/<1|2> acts
    like a GitHub release asset: without "Accept: application/octet-stream" it returns JSON about the
    asset, with it a 302 to /signed/<name>?sig=..., which, like the storage host GitHub redirects to,
    rejects any Authorization header (400) and serves /good/<name>. /redirect-http/<name> redirects to
    plain http on another host."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SRV), **kwargs)

    def log_message(self, *args):
        pass

    def do_GET(self):
        auth, accept = self.headers.get("Authorization"), self.headers.get("Accept")
        REQUESTS.append((self.path, auth, accept))
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith(("/auth/", "/api/")) and auth != f"Bearer {TOKEN}":
            return self.send_error(401)
        if path.startswith("/api/assets/"):
            name = ASSETS.get(path.rsplit("/", 1)[1])
            if name is None:
                return self.send_error(404)
            if accept != "application/octet-stream":
                body = json.dumps({"name": name, "url": path}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(302)
            self.send_header("Location", f"/signed/{name}?sig=abc")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path.startswith("/redirect-http/"):   # a redirect to plain http on another host
            self.send_response(302)
            self.send_header("Location", "http://index.example.invalid/" + path.rsplit("/", 1)[1])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path.startswith("/signed/"):
            if auth is not None:
                return self.send_error(400, "Only one auth mechanism allowed")
            self.path = "/good/" + path.rsplit("/", 1)[1]
        return super().do_GET()


def requests_since(n):
    return REQUESTS[n:]


TMP = Path(tempfile.mkdtemp(prefix="check_prepare-")).resolve()
SRV = TMP / "srv"
try:
    CHUNKS = DATA / "chunks" / "chunks.jsonl"
    INDEX = DATA / "index"
    CUR_SHA = sha256(CHUNKS)
    assert json.loads((INDEX / "meta.json").read_text(encoding="utf-8"))["chunks_sha256"] == CUR_SHA, \
        "data/index/ does not belong to data/chunks/chunks.jsonl: fix the repo data before this check"
    ALL_SKIPPED = (line("raw", "ok", "check_raw.py: check_raw passed; check_stackexchange.py: OK"),
                   line("chunks", "skipped", CUR_SHA[:12] + r".*check_chunks\.py: check_chunks passed"),
                   line("models", "skipped", f"{EMB} present.*{MINI} present"),
                   line("index", "skipped"))

    # ---- a: current data, everything skipped, nothing written ----
    data_before, hf_before = state(DATA), state(HF_HUB_CACHE, hash_files=False)
    expect("a1 current data, --check-only", run(ROOT, "--check-only"), 0, *ALL_SKIPPED,
           r"^prepare_data: nothing to do", absent=[STUB])
    for case in ("a2 current data", "a3 current data, second run"):
        expect(case, run(ROOT), 0, *ALL_SKIPPED, r"^prepare_data: ready in \d+\.\d s$", absent=[STUB])
        assert state(DATA) == data_before, f"case {case}: files under data/ changed: {diff(data_before, state(DATA))}"
        assert sha256(CHUNKS) == CUR_SHA
    assert state(HF_HUB_CACHE, hash_files=False) == hf_before, "case a: the HF cache changed"
    print("case e1 models present, offline run, HF cache unchanged: ok (from case a)")

    # ---- b: chunks missing or altered ----
    vol = TMP / "vol_b"
    shutil.copytree(INDEX, vol / "index")
    vchunks = vol / "chunks" / "chunks.jsonl"
    expect("b1 chunks missing, --check-only", run(ROOT, "--check-only", DATA_DIR=vol), 2,
           line("chunks", "would build chunks"), line("index", "skipped"), absent=[STUB])
    assert not vchunks.exists(), "case b1: --check-only wrote the chunks"
    expect("b2 chunks missing (DATA_DIR, matching CHUNKS_PATH)", run(ROOT, DATA_DIR=vol, CHUNKS_PATH=vchunks), 0,
           line("chunks", "built chunks", CUR_SHA[:12]), line("index", "skipped"), absent=[STUB])
    assert sha256(vchunks) == CUR_SHA, "case b2: rebuilt chunks differ from data/chunks/chunks.jsonl"
    vchunks.write_bytes(b"\n".join(vchunks.read_bytes().split(b"\n")[:-2]) + b"\n")   # drop the last chunk
    assert sha256(vchunks) != CUR_SHA
    expect("b3 chunks altered (--data-dir)", run(ROOT, "--data-dir", vol), 0,
           line("chunks", "replaced chunks", CUR_SHA[:12]), line("index", "skipped"), absent=[STUB])
    assert sha256(vchunks) == CUR_SHA, "case b3: replaced chunks differ from data/chunks/chunks.jsonl"
    mtime = vchunks.stat().st_mtime_ns
    expect("b4 second run", run(ROOT, "--data-dir", vol), 0, line("chunks", "skipped", CUR_SHA[:12]),
           line("index", "skipped"), absent=[STUB])
    assert vchunks.stat().st_mtime_ns == mtime, "case b4: current chunks were rewritten"
    assert not [p for p in vol.rglob("*") if p.name not in ("chunks", "index", "chunks.jsonl",
                                                             "embeddings.npy", "meta.json")], "case b: stray files"
    assert state(DATA) == data_before, "case b: files under data/ changed"

    # ---- c: stale or missing index ----
    vol = TMP / "vol_c"
    shutil.copytree(INDEX, vol / "index")
    (vol / "chunks").mkdir()
    shutil.copyfile(CHUNKS, vol / "chunks" / "chunks.jsonl")
    meta_path = vol / "index" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["format_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    stale = state(vol)
    expect("c1 stale meta, --check-only", run(ROOT, "--check-only", "--data-dir", vol), 2,
           line("index", "would rebuild index", "stale index"), r"^prepare_data: would do work", absent=[STUB])
    assert state(vol) == stale, "case c1: --check-only changed the data dir"
    stub_call = (rf"^STUB build_index chunks={re.escape(str(vol / 'chunks' / 'chunks.jsonl'))} "
                 rf"index={re.escape(str(vol / 'index'))}$")
    out = expect("c2 stale meta, build_index stubbed", run(ROOT, "--data-dir", vol, STUB_INDEX_FROM=INDEX), 0,
                 r"^\[index\] rebuilding index .*stale index.*about 40 min", stub_call,
                 line("index", "rebuilt index"), r"^prepare_data: ready in")
    assert len(re.findall(STUB, out, re.M)) == 1, "case c2: build_index not called exactly once"
    assert sha256(meta_path) == sha256(INDEX / "meta.json"), "case c2: index not replaced"
    good_meta = meta_path.read_bytes()
    for case, bad, why in (("truncated meta.json", good_meta[:len(good_meta) // 2], ""),
                           ("meta.json not a JSON object", b"[]\n", "meta.json is not a JSON object")):
        meta_path.write_bytes(bad)
        expect(f"c2 {case}, --check-only", run(ROOT, "--check-only", "--data-dir", vol), 2,
               line("index", "would rebuild index", re.escape(why)), absent=[STUB])
        assert meta_path.read_bytes() == bad, f"case c2 {case}: --check-only changed meta.json"
        out = expect(f"c2 {case}, build_index stubbed", run(ROOT, "--data-dir", vol, STUB_INDEX_FROM=INDEX), 0,
                     stub_call, line("index", "rebuilt index"))
        assert len(re.findall(STUB, out, re.M)) == 1, f"case c2 {case}: build_index not called exactly once"
        assert meta_path.read_bytes() == good_meta, f"case c2 {case}: index not replaced"
    shutil.rmtree(vol / "index")
    expect("c3 index missing, --check-only", run(ROOT, "--check-only", "--data-dir", vol), 2,
           line("index", "would build index", "missing"), absent=[STUB])
    assert not (vol / "index").exists(), "case c3: --check-only created the index dir"
    out = expect("c4 index missing, build_index stubbed", run(ROOT, DATA_DIR=vol, STUB_INDEX_FROM=INDEX), 0,
                 r"^\[index\] building index .*about 40 min", stub_call, line("index", "built index"))
    assert len(re.findall(STUB, out, re.M)) == 1, "case c4: build_index not called exactly once"
    expect("c5 after the build", run(ROOT, "--data-dir", vol), 0, line("index", "skipped"), absent=[STUB])
    shutil.rmtree(vol / "index")
    expect("c6 build_index raises", run(ROOT, "--data-dir", vol, STUB_INDEX_RAISE=1), 1,
           r"^Traceback", r"^RuntimeError: stub build failed$",
           r"^prepare_data: FAILED: unexpected RuntimeError: stub build failed")
    shutil.copytree(INDEX, vol / "index")

    # ---- d: raw snapshot altered, in a temp copy of the repository ----
    repo = TMP / "repo"
    shutil.copytree(ROOT / "corpus", repo / "corpus", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(DATA / "raw", repo / "data" / "raw")
    raw = repo / "data" / "raw"
    expect("d0 unaltered copy", run(repo, "--check-only", "--data-dir", vol), 0, *ALL_SKIPPED)
    doc = sorted((raw / "docs").rglob("*.html"))[0]
    code = sorted((raw / "code").rglob("*.c"))[0]
    for case, path, why in (("d1 doc page altered", doc, "doc file differs from its latest ingest log row"),
                            ("d2 code file altered", code, "manifest stale")):
        original = path.read_bytes()
        flip_letter(path)
        for mode in ((), ("--check-only",)):
            expect(f"{case} {' '.join(mode)}".strip(), run(repo, *mode), 1,
                   r"^prepare_data: FAILED: data/raw/ differs from the committed snapshot",
                   r"check_raw\.py failed", re.escape(why), absent=[r"^\[chunks\]", STUB])
        path.write_bytes(original)
    answers = raw / "stackexchange" / "answers.jsonl"
    original = answers.read_bytes()
    flip_letter(answers)
    expect("d2 answers.jsonl altered", run(repo), 1,
           r"^prepare_data: FAILED: data/raw/ differs from the committed snapshot", r"check_stackexchange\.py failed",
           r"answers\.jsonl differs from the frozen snapshot", absent=[r"^\[chunks\]", STUB])
    answers.write_bytes(original)
    marker = raw / "docs" / "_PIN.txt"
    marker.write_text("x\n", encoding="utf-8")
    expect("d3 extra file in data/raw", run(repo), 1, r"check_raw\.py failed", r"not in sources\.csv",
           absent=[r"^\[chunks\]"])
    marker.unlink()
    answers.rename(TMP / "answers.jsonl")
    expect("d4 answers.jsonl missing", run(repo), 1, r"check_stackexchange\.py failed", r"answers\.jsonl",
           absent=[r"^\[chunks\]"])
    (TMP / "answers.jsonl").rename(answers)
    raw.rename(TMP / "raw_moved")
    expect("d5 data/raw missing", run(repo), 1, r"^prepare_data: FAILED: .*data/raw is missing",
           absent=[r"^\[chunks\]"])
    (TMP / "raw_moved").rename(raw)
    expect("d6 data dir inside data/raw", run(repo, "--data-dir", raw / "vol"), 1,
           r"^prepare_data: FAILED: .*inside .*data/raw", absent=[r"^\[raw\]"])
    expect("d7 CHUNKS_PATH outside the data dir", run(repo, "--data-dir", vol, CHUNKS_PATH=TMP / "other.jsonl"), 1,
           rf"^prepare_data: FAILED: CHUNKS_PATH={re.escape(str(TMP / 'other.jsonl'))} is not "
           rf"{re.escape(str(vol / 'chunks' / 'chunks.jsonl'))}", absent=[r"^\[raw\]"])
    expect("d7 CHUNKS_PATH unset, data dir outside data/", run(repo, "--data-dir", vol, CHUNKS_PATH=None), 1,
           rf"^prepare_data: FAILED: the data dir {re.escape(str(vol))} is not .*data, so CHUNKS_PATH must be set to "
           rf"{re.escape(str(vol / 'chunks' / 'chunks.jsonl'))}", absent=[r"^\[raw\]"])
    expect("d7 bad argument", run(repo, "--no-such-flag"), 1, r"^prepare_data: FAILED: bad arguments: ",
           absent=[r"^\[raw\]"])
    assert not (raw / "vol").exists() and not (repo / "data" / "chunks").exists() \
        and not (repo / "data" / "index").exists(), "case d: a failed run wrote files"
    expect("d8 restored copy", run(repo, "--check-only", "--data-dir", vol), 0, *ALL_SKIPPED)
    build = repo / "corpus" / "build_chunks.py"
    original = build.read_text(encoding="utf-8")
    build.write_text(original + BROKEN_WRITE_CHUNKS, encoding="utf-8")
    before = state(vol)
    for mode in ((), ("--check-only",)):
        expect(f"d9 write_chunks drops a code chunk {' '.join(mode)}".strip(), run(repo, *mode, "--data-dir", vol), 1,
               r"^prepare_data: FAILED: corpus/check_chunks\.py failed: AssertionError: .*non-blank lines in no chunk",
               absent=[r"^\[chunks\]", STUB])
    assert state(vol) == before, "case d9: the data dir changed"
    build.write_text(original, encoding="utf-8")

    # ---- e: models ----
    hf = TMP / "hf_empty"
    hf.mkdir()
    expect("e2 empty HF_HOME, --check-only",
           run(ROOT, "--check-only", "--data-dir", vol, HF_HOME=hf, HF_HUB_CACHE=None), 2,
           line("models", "would download", f"{EMB} not in the cache, would download.*{MINI} not in the cache"),
           absent=[STUB])
    assert not list(hf.rglob("models--*")), "case e2: --check-only wrote to the HF cache"
    mini_snap = Path(f"models--{hr.DEFAULT_RERANKER.replace('/', '--')}") / "snapshots" / \
        hr.RERANKERS[hr.DEFAULT_RERANKER]
    hf_part = TMP / "hf_partial"
    (hf_part / "hub" / mini_snap).mkdir(parents=True)
    shutil.copyfile(Path(HF_HUB_CACHE) / mini_snap / "config.json", hf_part / "hub" / mini_snap / "config.json")
    expect("e2 snapshot without weights, --check-only",
           run(ROOT, "--check-only", "--data-dir", vol, HF_HOME=hf_part, HF_HUB_CACHE=None), 2,
           line("models", "would download", f"{EMB} not in the cache.*{MINI} in the cache but failed to load "
                r"\(\w+: .*\), would download the missing files"), absent=[STUB])
    expect("e3 empty HF_HOME, offline", run(ROOT, "--data-dir", vol, HF_HOME=hf, HF_HUB_CACHE=None), 1,
           rf"^prepare_data: FAILED: {EMB} is not in the Hugging Face cache .* and the download failed",
           absent=[r"^\[index\]", STUB])
    expect("e4 RERANK_MODEL=none", run(ROOT, "--check-only", RERANK_MODEL="none"), 0,
           line("models", "skipped", f"{EMB} present; no reranker"), absent=[r"ms-marco"])
    expect("e5 RERANK_MODEL=bge-reranker-base", run(ROOT, "--check-only", RERANK_MODEL=BGE_RR), 0,
           line("models", "skipped", f"{EMB} present.*{re.escape(BGE_RR)}@{hr.RERANKERS[BGE_RR][:7]} present"),
           absent=[r"ms-marco"])
    expect("e6 RERANK_MODEL unknown", run(ROOT, "--check-only", RERANK_MODEL="no/such-model"), 1,
           r"^prepare_data: FAILED: RERANK_MODEL='no/such-model'")
    if NETWORK:
        hf = TMP / "hf_dl"
        rel = lambda repo_id, rev: Path(f"models--{repo_id.replace('/', '--')}") / "snapshots" / rev   # noqa: E731
        emb_rel = rel(hr.EMBED_MODEL, hr.EMBED_REVISION)
        shutil.copytree(Path(HF_HUB_CACHE) / emb_rel, hf / "hub" / emb_rel)   # resolves the links: real files
        expect("e7 reranker missing, online", run(ROOT, "--data-dir", vol, HF_HOME=hf, HF_HUB_CACHE=None,
                                                  HF_HUB_OFFLINE=None), 0,
               line("models", "downloaded", f"{EMB} present; downloaded {MINI}"), line("index", "skipped"),
               absent=[STUB])
        mini_rel = rel(hr.DEFAULT_RERANKER, hr.RERANKERS[hr.DEFAULT_RERANKER])
        local = {p.name: sha256(p) for p in (Path(HF_HUB_CACHE) / mini_rel).iterdir()}
        got = {p.name: sha256(p) for p in (hf / "hub" / mini_rel).iterdir()}
        assert {"config.json", "model.safetensors"} <= set(got), f"case e7: downloaded files {sorted(got)}"
        assert all(local.get(k) == v for k, v in got.items()), "case e7: downloaded files differ from the local cache"
        print(f"case e7 downloaded files: {sorted(got)}, all byte-identical to the local cache")
        expect("e8 after the download, offline",
               run(ROOT, "--check-only", "--data-dir", vol, HF_HOME=hf, HF_HUB_CACHE=None), 0,
               line("models", "skipped", f"{EMB} present.*{MINI} present"))
    else:
        print("case e7/e8 (download into an empty cache) NOT RUN: --no-network")

    # ---- f: index download ----
    good_meta = json.loads((INDEX / "meta.json").read_text(encoding="utf-8"))
    for name in ("good", "auth", "altered", "truncated", "otherchunks", "nosha"):
        shutil.copytree(INDEX, SRV / name)
    for name, change in (("altered", lambda m: m.update(format_sha256="0" * 64)),
                         ("otherchunks", lambda m: m.update(chunks_sha256="1" * 64)),
                         ("nosha", lambda m: m.pop("embeddings_sha256"))):
        m = dict(good_meta)
        change(m)
        (SRV / name / "meta.json").write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    emb = (SRV / "truncated" / "embeddings.npy").read_bytes()
    (SRV / "truncated" / "embeddings.npy").write_bytes(emb[:len(emb) // 2])
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), IndexServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    host = re.escape(f"127.0.0.1:{port}")
    with socket.socket() as s:   # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]

    vol = TMP / "vol_f"
    vindex = vol / "index"
    (vol / "chunks").mkdir(parents=True)
    shutil.copyfile(CHUNKS, vol / "chunks" / "chunks.jsonl")
    want = {n: (INDEX / n).read_bytes() for n in ("meta.json", "embeddings.npy")}

    def index_is_good(case):
        got = {n: (vindex / n).read_bytes() for n in want if (vindex / n).exists()}
        assert got == want, f"case {case}: {vindex} is not byte-identical to data/index/"
        files = sorted(p.relative_to(vol).as_posix() for p in vol.rglob("*") if p.is_file())
        assert files == ["chunks/chunks.jsonl", "index/embeddings.npy", "index/meta.json"], \
            f"case {case}: files in the data dir: {files}"

    def no_token(case, out, *more):
        """No token, no escaped form of one, and no whitespace-separated part of one is in the output."""
        for tok in (TOKEN, WRONG_TOKEN, *more):
            forms = {tok, repr(tok)[1:-1], repr(tok.encode())[2:-1], json.dumps(tok)[1:-1],
                     urllib.parse.quote(tok, safe="")} | {part for part in tok.split() if len(part) >= 8}
            leaked = sorted(f for f in forms if f and f in out)
            assert not leaked, f"case {case}: {len(leaked)} form(s) of the token are in the output"

    dl_ok = line("index", "downloaded index", rf"from {host}.*verified.*10559 rows")
    n = len(REQUESTS)
    expect("f1 index missing, INDEX_URL, --check-only", run(ROOT, "--check-only", "--data-dir", vol,
                                                             INDEX_URL=f"{base}/good"), 2,
           line("index", "would download index", rf"from {host}"), r"^prepare_data: would do work in index",
           absent=[STUB])
    assert not requests_since(n), f"case f1: --check-only made requests: {requests_since(n)}"
    assert not vindex.exists(), "case f1: --check-only created the index dir"
    n = len(REQUESTS)
    expect("f2 index missing, INDEX_URL", run(ROOT, "--data-dir", vol, INDEX_URL=f"{base}/good/"), 0,
           dl_ok, r"^prepare_data: ready in", absent=[STUB, r"^\[index\] building"])
    assert sorted(r[0] for r in requests_since(n)) == ["/good/embeddings.npy", "/good/meta.json"], \
        f"case f2: requests {requests_since(n)}"
    index_is_good("f2")
    n = len(REQUESTS)
    expect("f3 second run with INDEX_URL", run(ROOT, "--data-dir", vol, INDEX_URL=f"{base}/good"), 0,
           line("index", "skipped"), absent=[STUB, r"download"])
    assert not requests_since(n), f"case f3: a current index was downloaded again: {requests_since(n)}"
    meta_path = vindex / "meta.json"
    m = dict(good_meta, format_sha256="0" * 64)
    meta_path.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    expect("f4 refused index, --index-url, --check-only",
           run(ROOT, "--check-only", "--data-dir", vol, "--index-url", f"{base}/good"), 2,
           line("index", "would download index", rf"from {host}.*stale index"), absent=[STUB])
    expect("f4 refused index, --index-url", run(ROOT, "--data-dir", vol, "--index-url", f"{base}/good"), 0,
           dl_ok, line("index", "downloaded index", "stale index"), absent=[STUB])
    index_is_good("f4")

    good_meta_sha = sha256(INDEX / "meta.json")
    for case, url, why, *extra in (
            ("altered meta", f"{base}/altered", r"StaleIndexError: .*format_sha256"),
            ("truncated embeddings", f"{base}/truncated", r"StaleIndexError: .*embeddings_sha256"),
            ("meta for other chunks", f"{base}/otherchunks", r"meta\.json is for chunks 111111111111, not "
                                                             + CUR_SHA[:12]),
            ("meta without embeddings_sha256", f"{base}/nosha", r"has no embeddings_sha256"),
            ("404", f"{base}/missing", r"HTTP Error 404"),
            ("connection refused", f"http://127.0.0.1:{closed_port}/good", r"URLError: .*refused"),
            ("redirect to plain http on another host", f"{base}/redirect-http",
             r"URLError: .*redirect to http://index\.example\.invalid/meta\.json refused: not https"),
            ("wrong INDEX_META_SHA256", f"{base}/good",
             rf"StaleIndexError: meta\.json sha256 {good_meta_sha[:12]} is not INDEX_META_SHA256 {'2' * 12}",
             dict(INDEX_META_SHA256="2" * 64))):
        shutil.rmtree(vindex)
        n = len(REQUESTS)
        here = host if "refused" not in case else re.escape(f"127.0.0.1:{closed_port}")
        out = expect(f"f5 {case}, build stub", run(ROOT, "--data-dir", vol, INDEX_URL=url, STUB_INDEX_FROM=INDEX,
                                                   **(extra[0] if extra else {})), 0,
                     rf"^\[index\] index download from {here} failed: .*{why}.*; building it instead",
                     line("index", "built index"))
        assert len(re.findall(STUB, out, re.M)) == 1, f"case f5 {case}: build_index not called exactly once"
        index_is_good(f"f5 {case}")
        if case in ("meta for other chunks", "wrong INDEX_META_SHA256"):
            assert [r[0] for r in requests_since(n)] == [url[len(base):] + "/meta.json"], \
                f"case f5 {case}: embeddings.npy was requested: {requests_since(n)}"

    meta_path.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    stale = state(vol)
    expect("f6 INDEX_DOWNLOAD_ONLY=1, truncated embeddings",
           run(ROOT, "--data-dir", vol, INDEX_URL=f"{base}/truncated", INDEX_DOWNLOAD_ONLY=1, STUB_INDEX_FROM=INDEX), 1,
           rf"^prepare_data: FAILED: the index .*stale index.*download from {host} failed: StaleIndexError: "
           r".*embeddings_sha256.*INDEX_DOWNLOAD_ONLY=1", absent=[STUB, r"^\[index\] (re)?building"])
    assert state(vol) == stale, f"case f6: the data dir changed: {diff(stale, state(vol))}"
    expect("f6 INDEX_DOWNLOAD_ONLY=1 without a URL",
           run(ROOT, "--data-dir", vol, INDEX_DOWNLOAD_ONLY=1, STUB_INDEX_FROM=INDEX), 1,
           r"^prepare_data: FAILED: the index .*stale index.*no index URL is set .*INDEX_DOWNLOAD_ONLY=1",
           absent=[STUB, r"^\[index\]"])
    assert state(vol) == stale, f"case f6: the data dir changed: {diff(stale, state(vol))}"
    expect("f6 INDEX_DOWNLOAD_ONLY=1, --check-only", run(ROOT, "--check-only", "--data-dir", vol,
                                                         INDEX_DOWNLOAD_ONLY=1), 2,
           line("index", "would fail", "stale index.*no index URL is set.*INDEX_DOWNLOAD_ONLY=1"),
           r"^prepare_data: would do work in index", absent=[STUB])
    shutil.rmtree(vindex)

    n = len(REQUESTS)
    out = expect("f7 token required, INDEX_TOKEN", run(ROOT, "--data-dir", vol, INDEX_URL=f"{base}/auth",
                                                       INDEX_TOKEN=TOKEN, INDEX_DOWNLOAD_ONLY=1), 0,
                 dl_ok, absent=[STUB])
    no_token("f7", out)
    got = requests_since(n)
    assert sorted(r[0] for r in got) == ["/auth/embeddings.npy", "/auth/meta.json"] \
        and all(r[1] == f"Bearer {TOKEN}" for r in got), f"case f7: requests {[(r[0], r[1] is not None) for r in got]}"
    index_is_good("f7")
    for case, token in (("no token", None), ("wrong token", WRONG_TOKEN)):
        shutil.rmtree(vindex, ignore_errors=True)   # the good index of f7, or none after the case before
        out = expect(f"f7 {case}, build stub", run(ROOT, "--data-dir", vol, INDEX_URL=f"{base}/auth", INDEX_TOKEN=token,
                                                   STUB_INDEX_FROM=INDEX), 0,
                     rf"^\[index\] index download from {host} failed: .*HTTP Error 401", STUB,
                     line("index", "built index"), absent=[r"^STUB env INDEX_TOKEN"])
        no_token(f"f7 {case}", out)
        shutil.rmtree(vindex)
        out = expect(f"f7 {case}, INDEX_DOWNLOAD_ONLY=1, index missing",
                     run(ROOT, "--data-dir", vol, INDEX_URL=f"{base}/auth", INDEX_TOKEN=token,
                         INDEX_DOWNLOAD_ONLY=1), 1,
                     r"^prepare_data: FAILED: the index .*missing.*HTTP Error 401.*INDEX_DOWNLOAD_ONLY=1",
                     absent=[STUB])
        no_token(f"f7 {case}, INDEX_DOWNLOAD_ONLY=1", out)
        assert not vindex.exists(), f"case f7 {case}: a refused download created the index dir"

    gh = dict(INDEX_META_URL=f"{base}/api/assets/1", INDEX_EMBEDDINGS_URL=f"{base}/api/assets/2", INDEX_TOKEN=TOKEN)
    n = len(REQUESTS)
    out = expect("f8 GitHub-like asset URLs, --check-only", run(ROOT, "--check-only", "--data-dir", vol, **gh), 2,
                 line("index", "would download index", rf"from {host}"), absent=[STUB])
    no_token("f8 --check-only", out)
    assert not requests_since(n), f"case f8: --check-only made requests: {requests_since(n)}"
    out = expect("f8 GitHub-like asset URLs", run(ROOT, "--data-dir", vol, INDEX_DOWNLOAD_ONLY=1, **gh), 0,
                 dl_ok, absent=[STUB])
    no_token("f8", out)
    got = [(urllib.parse.urlsplit(r[0]).path, r[1], r[2]) for r in requests_since(n)]
    assert sorted(got) == sorted([("/api/assets/1", f"Bearer {TOKEN}", "application/octet-stream"),
                                  ("/api/assets/2", f"Bearer {TOKEN}", "application/octet-stream"),
                                  ("/signed/meta.json", None, "application/octet-stream"),
                                  ("/signed/embeddings.npy", None, "application/octet-stream")]), \
        f"case f8: requests {[(p, a is not None, acc) for p, a, acc in got]}"
    index_is_good("f8")
    shutil.rmtree(vindex)

    n = len(REQUESTS)
    for case, args, env, why in (
            ("only INDEX_META_URL", (), dict(INDEX_META_URL=f"{base}/good/meta.json"),
             "INDEX_META_URL and INDEX_EMBEDDINGS_URL must be set together"),
            ("INDEX_URL and INDEX_META_URL", (), dict(gh, INDEX_URL=f"{base}/good"),
             "set either INDEX_URL .* or INDEX_META_URL and INDEX_EMBEDDINGS_URL, not both"),
            ("--index-url and INDEX_EMBEDDINGS_URL", ("--index-url", f"{base}/good"), gh,
             "set either INDEX_URL .* or INDEX_META_URL and INDEX_EMBEDDINGS_URL, not both"),
            ("file URL", (), dict(INDEX_URL=f"file://{INDEX}"), "must be an http:// or https:// URL"),
            ("token over plain http to another host", (), dict(INDEX_URL="http://index.example.invalid/x",
                                                               INDEX_TOKEN=TOKEN),
             r"must be https \(plain http only to localhost\)"),
            ("plain http to another host, no token", (), dict(INDEX_URL="http://index.example.invalid/x"),
             r"must be https \(plain http only to localhost\)"),
            ("INDEX_META_SHA256 not 64 hex digits", (), dict(INDEX_URL=f"{base}/good", INDEX_META_SHA256="abc"),
             "INDEX_META_SHA256 must be 64 hex digits"),
            ("token with a tab inside", (), dict(INDEX_URL=f"{base}/auth", INDEX_TOKEN=TAB_TOKEN),
             "INDEX_TOKEN contains whitespace or a control character after the ends are stripped; it is not shown"),
            ("token with a space inside and a newline at the end", (),
             dict(INDEX_URL=f"{base}/auth", INDEX_TOKEN=SPACE_TOKEN),
             "INDEX_TOKEN contains whitespace or a control character after the ends are stripped; it is not shown"),
            ("token with a carriage return inside", (), dict(INDEX_URL=f"{base}/auth", INDEX_TOKEN=CR_TOKEN),
             "INDEX_TOKEN contains whitespace or a control character after the ends are stripped; it is not shown"),
            ("INDEX_DOWNLOAD_ONLY=yes", (), dict(INDEX_DOWNLOAD_ONLY="yes"), "INDEX_DOWNLOAD_ONLY must be 1 or 0")):
        out = expect(f"f9 {case}", run(ROOT, "--data-dir", vol, *args, **env), 1,
                     rf"^prepare_data: FAILED: .*{why}", absent=[r"^\[raw\]", STUB])
        no_token(f"f9 {case}", out, TAB_TOKEN, SPACE_TOKEN, CR_TOKEN)
    assert not requests_since(n), f"case f9: requests {requests_since(n)}"
    assert not vindex.exists(), "case f9: the index dir was created"

    for case, tok in (("trailing \\r\\n", TOKEN + "\r\n"), ("trailing \\n", TOKEN + "\n"),
                      ("surrounding spaces", "  " + TOKEN + " \t")):
        n = len(REQUESTS)
        out = expect(f"f9 token with {case}, stripped", run(ROOT, "--data-dir", vol, INDEX_URL=f"{base}/auth",
                                                               INDEX_TOKEN=tok, INDEX_DOWNLOAD_ONLY=1), 0,
                     dl_ok, absent=[STUB])
        no_token(f"f9 {case}", out, tok)
        got = requests_since(n)
        assert len(got) == 2 and all(r[1] == f"Bearer {TOKEN}" for r in got), \
            f"case f9 {case}: the server did not get the stripped token on both requests"
        index_is_good(f"f9 {case}")
        shutil.rmtree(vindex)
    # https never redirects to plain http, not even to localhost (no https test server here, so the
    # redirect handler is called directly)
    for frm, to, ok in (("https://h.example/a", "http://127.0.0.1/a", False),
                        ("https://h.example/a", "http://localhost:8000/a", False),
                        ("https://h.example/a", "http://other.example/a", False),
                        ("http://127.0.0.1/a", "http://other.example/a", False),
                        ("http://127.0.0.1/a", "http://localhost/b", True),
                        ("https://h.example/a", "https://storage.example/b?sig=x", True)):
        try:
            prepare_data.HttpsRedirects().redirect_request(urllib.request.Request(frm), None, 302, "Found", {}, to)
            got = True
        except urllib.error.URLError:
            got = False
        assert got == ok, f"case f10 redirect {frm} -> {to}: followed {got}, want {ok}"
    print("case f10 redirects: https -> http (also localhost) and http -> another host refused; "
          "http localhost -> localhost and https -> https followed: ok")
    out = expect("f10 INDEX_META_SHA256 right", run(ROOT, "--data-dir", vol, INDEX_URL=f"{base}/good",
                                                    INDEX_META_SHA256=good_meta_sha.upper(), INDEX_DOWNLOAD_ONLY=1), 0,
                 dl_ok, absent=[STUB])
    index_is_good("f10 INDEX_META_SHA256 right")
    shutil.rmtree(vindex)
    out = expect("f10 traceback with the token in it", run(ROOT, "--data-dir", vol, INDEX_TOKEN=TOKEN,
                                                           STUB_INDEX_RAISE=f"leak {TOKEN} {TOKEN!r}"), 1,
                 r"^Traceback", r"^RuntimeError: stub build failed: leak <INDEX_TOKEN> '<INDEX_TOKEN>'$",
                 r"^prepare_data: FAILED: unexpected RuntimeError: stub build failed: leak <INDEX_TOKEN>",
                 absent=[r"^STUB env INDEX_TOKEN"])
    no_token("f10 traceback", out)
    assert not vindex.exists(), "case f10: a failed build left an index"
    server.shutdown()
    assert state(DATA) == data_before, f"files under data/ changed: {diff(data_before, state(DATA))}"
    assert state(HF_HUB_CACHE, hash_files=False) == hf_before, "the HF cache changed"
finally:
    shutil.rmtree(TMP, ignore_errors=True)
print("check_prepare passed" + ("" if NETWORK else " (without the download case)"))
