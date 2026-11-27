# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Check data/chunks/chunks.jsonl against the raw files and print counts.

Every chunk must have a unique id, a URL and non-empty text of at most MAX_CHARS.
Code chunks must match their lines in the raw file exactly, and doc anchors must
exist in their page, so every citation can be checked against its source.
"""
import collections
import csv
import json
import re

from build_chunks import KEYS, MAX_CHARS, OUT, indexed_answers
from common import ROOT, RAW, doc_rel, read_sources

chunks = [json.loads(line) for line in open(OUT, encoding="utf-8")]
assert chunks, "no chunks"

ids = [c["chunk_id"] for c in chunks]
assert len(ids) == len(set(ids)), "duplicate chunk_id"
for c in chunks:
    assert list(c) == KEYS, c["chunk_id"]
    assert c["url"] and c["text"].strip() and c["system"] and c["license"], c["chunk_id"]
    assert len(c["text"]) <= MAX_CHARS, (c["chunk_id"], len(c["text"]))
    assert c["source_type"] in ("doc", "code", "stackexchange"), c["chunk_id"]

# code: text is exactly lines line_start..line_end, and the URL points at those lines of the pinned commit
with open(ROOT / "corpus" / "code_manifest.csv", newline="", encoding="utf-8") as f:
    manifest = {(m["system"], m["version"], m["path"]): m for m in csv.DictReader(f)}
files, symbols = {}, collections.defaultdict(set)
for c in (c for c in chunks if c["source_type"] == "code"):
    m = manifest[(c["system"], c["version"], c["title"])]
    if c["path"] not in files:
        files[c["path"]] = (ROOT / c["path"]).read_text(encoding="utf-8", errors="replace").splitlines()
    lines = files[c["path"]]
    a, b = c["line_start"], c["line_end"]
    assert 1 <= a <= b <= len(lines), c["chunk_id"]
    assert c["text"] == "\n".join(lines[a - 1:b]), f"text differs from the file: {c['chunk_id']}"
    assert c["commit"] == m["commit"] and c["tag"] == m["tag"], c["chunk_id"]
    assert c["url"].endswith(f"/blob/{m['commit']}/{m['path']}#L{a}-L{b}"), c["chunk_id"]
    symbols[(c["system"], c["version"], c["title"])].update(c["symbols"])
covered_lines = collections.defaultdict(set)
for c in (c for c in chunks if c["source_type"] == "code"):
    covered_lines[c["path"]].update(range(c["line_start"], c["line_end"] + 1))
for path, lines in files.items():
    lost = [i for i, l in enumerate(lines, 1) if l.strip() and i not in covered_lines[path]]
    assert not lost, f"{path}: {len(lost)} non-blank lines in no chunk, first at line {lost[0]}"
for key, m in manifest.items():
    assert key in symbols, f"no chunks for {key}"
    missing = set(filter(None, m["functions"].split(";"))) - symbols[key]
    assert not missing, f"functions without a chunk in {key}: {sorted(missing)[:5]}"

# docs: every page has chunks, and every anchor exists in its page
pages = collections.defaultdict(str)
for c in (c for c in chunks if c["source_type"] == "doc"):
    if c["path"] not in pages:
        pages[c["path"]] = (ROOT / c["path"]).read_text(encoding="utf-8")
    if c["anchor"]:
        a = re.escape(c["anchor"])
        assert re.search(rf'(id|name|_id)="{a}"', pages[c["path"]]), f"anchor not in page: {c['chunk_id']}"
        assert "#" not in c["url"] or c["url"].endswith(f"#{c['anchor']}"), c["chunk_id"]
for row in read_sources("doc"):
    if row["version"] != "all":
        p = (RAW / "docs" / row["system"] / row["version"] / doc_rel(row)).relative_to(ROOT).as_posix()
        assert p in pages, f"no chunks for {p}"

# Stack Exchange: the index holds exactly the answers in the curated list
answers = indexed_answers()
se = [c for c in chunks if c["source_type"] == "stackexchange"]
covered = {(c["site"], c["answer_id"]) for c in se}
assert covered == answers, (f"{len(answers - covered)} listed answers have no chunk, "
                            f"{len(covered - answers)} unlisted answers were indexed")
for c in se:
    assert c["url"].endswith(f"/a/{c['answer_id']}") and c["author"] and c["question_id"], c["chunk_id"]

print("chunks", len(chunks))
for key in ("source_type", "system"):
    print(key, dict(collections.Counter(c[key] for c in chunks)))
print("by source and version", dict(sorted(collections.Counter(
    (c["source_type"], c["system"], c["version"]) for c in chunks if c["source_type"] != "stackexchange").items())))
sizes = sorted(len(c["text"]) for c in chunks)
print("chars per chunk: median", sizes[len(sizes) // 2], "p90", sizes[9 * len(sizes) // 10], "max", sizes[-1])
print("Stack Exchange answers indexed", len(covered), "(all of stackexchange_ids.csv, nothing else)")
print("check_chunks passed")
