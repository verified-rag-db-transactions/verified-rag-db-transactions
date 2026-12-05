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

from build_chunks import KEYS, MAX_CHARS, OUT, Walker, indexed_answers, render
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

# docs: no chunk comes from a PostgreSQL "See Also" section (<div class="refsect1"> whose <h2>
# is "See Also"). These sections are bare lists of links to other reference pages, e.g.
# "COMMIT, ROLLBACK, START TRANSACTION, SAVEPOINT": short chunks that match a query by its
# command names alone. Each one must be link-only (no nested section, and no text outside the
# heading and the links but separators), so skipping it drops no prose. Two ways to fail: a
# chunk whose section path ends in "See Also", or a chunk of the page with a paragraph equal
# to the section's link list (in case the section was merged into its parent).
SEE_ALSO = "See Also"
see_also_sections, see_also_bad = [], []
for path in sorted(p for p in doc_by_path if "/postgresql/" in p):
    for c in doc_by_path[path]:
        if c["section"].split(" > ")[-1] == SEE_ALSO:
            see_also_bad.append(f"{c['chunk_id']} (section {c['section']!r})")
    if f">{SEE_ALSO}</h2>" not in pages[path]:
        continue
    soup = BeautifulSoup(pages[path], "html.parser")
    for div in soup.select("div.refsect1"):
        h2 = div.find("h2")
        if h2 is None or " ".join(h2.get_text(" ").split()) != SEE_ALSO:
            continue
        assert not div.find("div", class_=re.compile(r"^(refsect|sect)")), f"{path}: See Also has a subsection"
        links = " ".join(div.get_text(" ").split()[2:])   # the link list as rendered, without the heading
        rest = BeautifulSoup(str(div), "html.parser")
        for t in rest.find_all(["h2", "a"]):
            t.decompose()
        assert re.fullmatch(r"[\s,.;]*", rest.get_text()), f"{path}: See Also has text outside links: {rest.get_text()!r}"
        see_also_sections.append((path, div.get("id"), links))
        for c in doc_by_path[path]:
            paras = {" ".join(p.replace("`", "").split()) for p in c["text"].split("\n\n")}
            if " ".join(links.replace(" ,", ",").split()) in paras:
                see_also_bad.append(f"{c['chunk_id']} (holds the See Also list {links!r})")
assert see_also_sections, "no See Also section found in the PostgreSQL pages"
assert not see_also_bad, f"{len(see_also_bad)} doc chunks from See Also sections:\n  " + "\n  ".join(see_also_bad)

# docs: no chunk ends with a definition-list term (<dt>) whose description starts the next chunk
# of the same section, e.g. "`SHARE` ( `ShareLock` )" at the end of one chunk and "Conflicts with
# the `ROW EXCLUSIVE` ..." at the start of the next. Each term is rendered with the chunker's own
# Walker after the same junk removal, without any <dd> or <dt> nested in it (SQLite leaves <dt>
# unclosed, so html.parser nests the <dd> inside it); a term can be several blocks ("-e pattern",
# "--extension=pattern"). What follows the term is the first block of its nested <dd>/<dt>, else of
# its next <dd>/<dt> sibling. A split is a chunk that ends with the first m >= 1 blocks of a term
# while the next chunk of its section (index + 1) starts with the rest of the term and what follows
# it (or with a first piece of that, when a long block was split).
def blocks_of(node):
    w = Walker("pg", "")
    w.walk(node)
    w.flush()
    return [render(*b) for sec in w.sections for b in sec["blocks"]]


by_id = {c["chunk_id"]: c for c in chunks}
dt_terms = 0
dt_split = []
for path, page_chunks in sorted(doc_by_path.items()):
    if "<dt" not in pages[path]:
        continue
    soup = BeautifulSoup(pages[path], "html.parser")
    for junk in soup.select("div.navheader, div.navfooter, div.toc, a.id_link, script, style, svg"):
        junk.decompose()
    seqs = []   # (term blocks, first block after the term)
    for dt in soup.find_all("dt"):
        nested = dt.find(["dt", "dd"])
        nxt = nested if nested is not None else dt.find_next_sibling(["dt", "dd"])
        term = BeautifulSoup(str(dt), "html.parser")
        for t in term.find_all(["dt", "dd"])[1:]:   # [0] is the <dt> itself
            t.decompose()
        term_blocks, after = blocks_of(term), blocks_of(nxt)[:1] if nxt is not None else []
        if term_blocks and after:
            seqs.append((term_blocks, after[0]))
    dt_terms += len(seqs)
    for c in page_chunks:
        head, _, i = c["chunk_id"].rpartition(":")
        nxt_chunk = by_id.get(f"{head}:{int(i) + 1}")
        if nxt_chunk is None:
            continue
        first = nxt_chunk["text"].split("\n\n", 1)[0]
        for term_blocks, after in seqs:
            for m in range(1, len(term_blocks) + 1):
                tail = "\n\n".join(term_blocks[:m])
                if c["text"] != tail and not c["text"].endswith("\n\n" + tail):
                    continue
                rest = "\n\n".join(term_blocks[m:] + [after])
                if nxt_chunk["text"].startswith(rest) or rest.startswith(first):
                    dt_split.append(f"{c['chunk_id']} ends with {tail[-60:]!r}")
                    break
            else:
                continue
            break
assert not dt_split, (f"{len(dt_split)} doc chunks end with a <dt> term whose description starts the next chunk:\n  "
                      + "\n  ".join(dt_split))

# docs: no chunk starts inside a description (<dd>) without its term. A chunk may begin with the
# repeated term lines of the descriptions it continues (outer list first, for a nested list); after
# those, its first paragraph must not be a block of a <dd> unless the term line right before it is
# that <dd>'s own term. The term of a <dd> is the text of the <dt> elements right before it (several
# for <dt><dt><dd>), or of the <dt> it is nested in (SQLite leaves <dt> unclosed).
def own_blocks(node):
    copy = BeautifulSoup(str(node), "html.parser")
    for t in copy.find_all(["dt", "dd"])[1:]:   # [0] is the node itself: nested entries are not its own
        t.decompose()
    return blocks_of(copy)


dd_orphans, dd_checked = [], 0
for path, page_chunks in sorted(doc_by_path.items()):
    if "<dd" not in pages[path]:
        continue
    soup = BeautifulSoup(pages[path], "html.parser")
    for junk in soup.select("div.navheader, div.navfooter, div.toc, a.id_link, script, style, svg"):
        junk.decompose()
    term_of = collections.defaultdict(set)   # a <dd> block -> the term texts it may follow
    terms = set()
    for dd in soup.find_all("dd"):
        if dd.parent is not None and dd.parent.name == "dt":
            dts = [dd.parent]
        else:
            dts = []
            for sib in dd.find_previous_siblings():
                if sib.name != "dt":
                    break
                dts.insert(0, sib)
        term = "\n\n".join(b for dt in dts for b in own_blocks(dt))
        if not term:
            continue
        terms.add(term)
        for b in own_blocks(dd):
            term_of[b].add(term)
        dd_checked += 1
    by_len = sorted(terms, key=len, reverse=True)
    for c in page_chunks:
        rest, last = c["text"], None
        while True:   # strip the leading term lines
            t = next((t for t in by_len if rest.startswith(t + "\n\n")), None)
            if t is None:
                break
            rest, last = rest[len(t) + 2:], t
        first = rest.split("\n\n", 1)[0]
        if first in term_of and last not in term_of[first]:
            dd_orphans.append(f"{c['chunk_id']} starts with {first[:70]!r}")
assert not dd_orphans, (f"{len(dd_orphans)} doc chunks start inside a <dd> without its term:\n  "
                        + "\n  ".join(dd_orphans))

# docs: facts the verifier needs a source for (Quanxing, PR #43: a wrong VACUUM answer passed
# because no indexed page said this). Every listed page must have a chunk that states it.
REQUIRED_STATEMENTS = {
    f"data/raw/docs/postgresql/{v}/sql-vacuum.html": "VACUUM cannot be executed inside a transaction block"
    for v in ("13", "15", "17")}
required_found = {}
for path, statement in REQUIRED_STATEMENTS.items():
    hits = [c["chunk_id"] for c in doc_by_path.get(path, [])
            if statement in " ".join(c["text"].replace("`", "").split())]
    assert hits, f"no chunk of {path} states {statement!r}"
    required_found[path] = hits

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
print("definition terms", dt_terms, "(<dt> with a <dd> or <dt> after it), none split from what follows it")
print("descriptions", dd_checked, "(<dd> with a term), no chunk starts inside one without its term line")
print("PostgreSQL See Also sections", len(see_also_sections), "on", len({p for p, _, _ in see_also_sections}),
      "pages, all link-only, none in a chunk")
docs = [c for c in chunks if c["source_type"] == "doc"]
short = [c for c in docs if len(c["text"]) < 80]
print("doc chunks", len(docs), "; under 80 characters", len(short), dict(collections.Counter(
    (c["system"], c["section"].split(" > ")[-1]) for c in short).most_common(8)))
for path, hits in required_found.items():
    print(f"{path}: {REQUIRED_STATEMENTS[path]!r} in {hits}")
print("Stack Exchange answers indexed", len(covered), "(all of stackexchange_ids.csv, nothing else)")
print("check_chunks passed")
