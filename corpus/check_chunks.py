# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Check data/chunks/chunks.jsonl against the raw files and print counts.

Every chunk must have a unique id, a URL and non-empty text of at most MAX_CHARS.
Code chunks must match their lines in the raw file exactly, and doc anchors must
exist in their page, so every citation can be checked against its source.
No doc chunk may contain a diagram-only label run from an <svg> syntax diagram,
or a show/hide toggle line of one.

Usage: python corpus/check_chunks.py [CHUNKS_FILE]   (default data/chunks/chunks.jsonl)
"""
import collections
import csv
import json
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, Comment

from build_chunks import KEYS, MAX_CHARS, OUT, indexed_answers
from common import ROOT, RAW, doc_rel, read_sources

CHUNKS = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT   # prepare_data.py checks a fresh build before using it
chunks = [json.loads(line) for line in open(CHUNKS, encoding="utf-8")]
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

# docs: no chunk text comes from an <svg> syntax diagram (SQLite draws its grammar as SVG,
# and the diagram labels are keyword lists that would outrank the real prose).
# Criterion: take every run of SVG_RUN consecutive label tokens (whitespace-split text of
# one <svg>, in document order) that does not occur anywhere in the page's own non-SVG text
# (script, style and comments removed too). Such a run can only have come from the diagram,
# so no chunk of that page may contain it. Ordinary keywords (ON, CONFLICT, expr) and
# phrases that the prose also uses are not flagged, because they occur outside the SVG.
# Backticks that the chunker adds around inline code are ignored when matching.
SVG_RUN = 3
SVG_TAGS = {"path", "polygon", "polyline", "circle", "ellipse", "rect", "line", "text", "tspan",
            "g", "title", "desc", "defs", "marker"}
svg_pages = svg_count = svg_runs = 0
svg_bad = []
doc_by_path = collections.defaultdict(list)
for c in (c for c in chunks if c["source_type"] == "doc"):
    doc_by_path[c["path"]].append(c)
for path, page_chunks in sorted(doc_by_path.items()):
    if not re.search(r"<svg\b", pages[path], re.I):
        continue
    soup = BeautifulSoup(pages[path], "html.parser")
    svgs = soup.find_all("svg")
    if not svgs:
        continue
    svg_pages += 1
    svg_count += len(svgs)
    for s in svgs:   # a diagram holds only drawing elements, so skipping <svg> drops no prose
        other = {d.name for d in s.find_all(True)} - SVG_TAGS
        assert not other, f"{path}: <svg> contains non-drawing elements {sorted(other)}"
    labels = [s.get_text(" ").split() for s in svgs]
    for junk in soup.find_all(["svg", "script", "style"]):
        junk.decompose()
    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        comment.extract()
    page_text = " " + " ".join(soup.get_text(" ").split()) + " "
    runs = {" ".join(L[i:i + SVG_RUN]) for L in labels for i in range(len(L) - SVG_RUN + 1)}
    runs = {r for r in runs if f" {r} " not in page_text}
    svg_runs += len(runs)
    for c in page_chunks:
        text = " " + " ".join(c["text"].replace("`", " ").split()) + " "
        found = sorted(r for r in runs if f" {r} " in text)
        if found:
            svg_bad.append(f"{c['chunk_id']} ({len(found)} runs, e.g. {found[0]!r})")
assert not svg_bad, f"{len(svg_bad)} chunks contain SVG diagram text:\n  " + "\n  ".join(svg_bad)

# docs: no chunk holds the show/hide toggle of a SQLite syntax diagram. Each toggle is a
# <p><b>name:</b><button onclick=hideorshow(...)>show|hide</button></p> that renders as a
# line such as "conflict-clause: hide", which is UI text, not documentation.
TOGGLE = re.compile(r"^[\w-]+: (show|hide)$")
toggle_bad = collections.Counter()
for c in (c for c in chunks if c["source_type"] == "doc"):
    n = sum(1 for line in c["text"].split("\n") if TOGGLE.match(line))
    if n:
        toggle_bad[c["chunk_id"]] = n
assert not toggle_bad, (f"{sum(toggle_bad.values())} toggle lines in {len(toggle_bad)} doc chunks:\n  "
                        + "\n  ".join(f"{k} ({n})" for k, n in sorted(toggle_bad.items())))
toggle_pages = toggle_count = 0   # toggles in the source pages, for the printout
for path in sorted(doc_by_path):
    if "hideorshow" not in pages[path]:
        continue
    n = len(BeautifulSoup(pages[path], "html.parser").select("button[onclick^=hideorshow]"))
    toggle_pages += n > 0
    toggle_count += n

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
print("SVG syntax diagrams", svg_count, "on", svg_pages, "doc pages,", svg_runs,
      f"diagram-only label runs of {SVG_RUN}, none in a chunk")
print("syntax diagram show/hide toggles", toggle_count, "on", toggle_pages, "doc pages, none in a chunk")
print("Stack Exchange answers indexed", len(covered), "(all of stackexchange_ids.csv, nothing else)")
print("check_chunks passed")
