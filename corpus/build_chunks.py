# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A4: split the raw corpus into tagged chunks, written to data/chunks/chunks.jsonl.

Docs are split by section (each chunk links to its #anchor; <svg> syntax diagrams
and their show/hide toggles, and the link-only PostgreSQL "See Also" sections, are
skipped), code by top-level C function or test group
(each chunk links to its lines at the pinned commit), and Stack Exchange answers by
paragraph. No chunk crosses a section, function or answer. Every chunk has the same
keys; fields that do not apply are null.

Only the answers listed in corpus/stackexchange_ids.csv (the curated list, which
leaves out eval questions) are indexed, not every answer in answers.jsonl.

Usage: python corpus/build_chunks.py
"""
import csv
import json
import re
from datetime import datetime, timezone

from bs4 import BeautifulSoup, Comment, NavigableString

from common import ROOT, RAW, doc_rel, read_log, read_sources

OUT = ROOT / "data" / "chunks" / "chunks.jsonl"
SE_IDS = ROOT / "corpus" / "stackexchange_ids.csv"
MAX_CHARS = 1500    # most passages fit bge-base's 512 tokens; 2.3% (mostly code) exceed it, see corpus/README.md
SMALL_UNIT = 500    # whole code units under this size may share a chunk
TINY_UNIT = 100     # code units under this size join the next unit

KEYS = ["chunk_id", "source_type", "system", "version", "title", "section", "url", "path",
        "anchor", "line_start", "line_end", "symbols", "tag", "commit",
        "site", "question_id", "answer_id", "score", "is_accepted", "author", "author_url",
        "created", "last_edited", "versions_mentioned", "license", "fetched_at", "text"]


def record(**kw):
    unknown = set(kw) - set(KEYS)
    assert not unknown, unknown
    return {k: kw.get(k) for k in KEYS}


# ---------- HTML to text blocks ----------

PG_SECTIONS = {"chapter", "sect1", "sect2", "sect3", "sect4", "sect5", "refentry", "refsect1",
               "refsect2", "refsect3", "simplesect", "section", "appendix", "preface", "part"}
BLOCK_TAGS = {"p", "div", "section", "blockquote", "ul", "ol", "dl", "dt", "dd", "table",
              "thead", "tbody", "tr", "caption", "figure", "hr", "center", "h5", "h6"}


def clean(s):
    return " ".join(s.split())


class Walker:
    """Walk HTML in document order and collect sections of text blocks.

    Each section is {"anchor", "path": [titles], "blocks": [(kind, text)], "ctx": [entries]},
    where kind is "text", "code" or "term" (the text of a definition-list <dt>), and ctx[i] is
    the tuple of definition-list entries (outermost first) that block i belongs to: an entry is
    one or more <dt> and the <dd> after them. pack_blocks keeps an entry in one chunk, or starts
    every chunk of its description with its term. PostgreSQL pages nest sections as
    <div class=sect2 id=...>. SQLite pages are flat: a heading (or a hidden <h _id=...> marker)
    starts a section.
    """

    def __init__(self, mode, page_title):
        self.mode = mode
        self.sections = [{"anchor": None, "path": [page_title], "blocks": [], "ctx": []}]
        self.stack = [self.sections[0]]   # pg: open section divs; sqlite: one entry per heading level
        self.levels = [0]
        self.buf = []
        self.entries = []   # open definition-list entries: [enclosing <dl>, id, has its <dd>]
        self.next_entry = 0

    def add(self, kind, text):
        self.stack[-1]["blocks"].append((kind, text))
        self.stack[-1]["ctx"].append(tuple(e[1] for e in self.entries))

    def flush(self):
        text = clean("".join(self.buf))
        self.buf.clear()
        if text and text not in ("|", "-"):
            self.add("text", text)

    def open_section(self, anchor, title, level=None):
        self.flush()
        if self.mode == "pg":
            path = self.stack[-1]["path"] + [title] if len(self.stack) > 1 else [title]
            sec = {"anchor": anchor, "path": path, "blocks": [], "ctx": []}
            self.stack.append(sec)
        else:
            while len(self.levels) > 1 and self.levels[-1] >= level:
                self.levels.pop()
                self.stack.pop()
            parent = self.stack[-1]["path"] if len(self.stack) > 1 else []
            sec = {"anchor": anchor, "path": parent + [title], "blocks": [], "ctx": []}
            self.stack.append(sec)
            self.levels.append(level)
        self.sections.append(sec)

    def walk(self, node):
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            self.buf.append(str(node))
            return
        name = node.name
        # <svg>: SQLite's syntax diagrams. Their shapes are attributes and their text labels
        # repeat the grammar as bare keyword lists, which would outrank the prose.
        if name in ("script", "style", "svg"):
            return
        if name == "pre":
            self.flush()
            code = node.get_text().strip("\n")
            if code.strip():
                self.add("code", code)
            return
        if self.mode == "pg" and name == "div" and node.get("id") and \
                PG_SECTIONS & set(node.get("class") or []):
            h = node.find(["h1", "h2", "h3", "h4"])
            if "refsect1" in node["class"] and h is not None and clean(h.get_text(" ")) == "See Also":
                see_also_links_only(node)
                return
            self.open_section(node["id"], clean(h.get_text(" ")) if h else node["id"])
            for c in node.children:
                self.walk(c)
            self.flush()
            self.stack.pop()
            return
        if name in ("h1", "h2", "h3", "h4"):
            if self.mode == "sqlite":
                prev = node.find_previous_sibling()
                anchor = node.get("id") or (prev.get("name") if prev is not None and prev.name == "a" else None)
                self.open_section(anchor, clean(node.get_text(" ")), int(name[1]))
            else:
                self.flush()   # pg headings are already in the section title
            return
        if name == "h" and node.get("_id"):   # SQLite's hidden per-entry marker, e.g. each PRAGMA
            self.open_section(node["_id"], clean(node.get_text(" ")), 5)
            return
        if name == "br":
            self.flush()
            return
        if name == "code":
            text = node.get_text()
            self.buf.append(f" `{clean(text)}` " if text.strip() else text)
            return
        if name in ("td", "th"):
            for c in node.children:
                self.walk(c)
            self.buf.append(" | ")
            return
        if name == "li":
            self.flush()
            self.buf.append("- ")
            for c in node.children:
                self.walk(c)
            self.flush()
            return
        if name == "dl":
            self.flush()
            for c in node.children:
                self.walk(c)
            self.flush()
            while self.entries and self.entries[-1][0] is node:
                self.entries.pop()
            return
        if name == "dd":
            dl = node.find_parent("dl")
            if self.entries and self.entries[-1][0] is dl:
                self.entries[-1][2] = True
        if name == "dt":
            # A <dt> starts an entry of its <dl>, or joins the open one if that has no <dd> yet
            # (<dt><dt><dd>). Entries are nested by <dl> only: SQLite leaves <dt> unclosed, so
            # html.parser nests the next <dt> inside the previous <dd>, but it is a sibling entry.
            self.flush()
            dl = node.find_parent("dl")
            entry = self.entries.pop() if self.entries and self.entries[-1][0] is dl else None
            if entry is None or entry[2]:
                entry = [dl, self.next_entry, False]
                self.next_entry += 1
            self.entries.append(entry)
            # The term's own text blocks become "term" blocks. With an unclosed <dt>, html.parser
            # nests the <dd> (or the next <dt>) inside it: the term ends there.
            blocks, start, marked = self.stack[-1]["blocks"], len(self.stack[-1]["blocks"]), False
            for c in node.children:
                if not marked and getattr(c, "name", None) in ("dt", "dd"):
                    self.flush()
                    self.mark_terms(blocks, start)
                    marked = True
                self.walk(c)
            self.flush()
            if not marked:
                self.mark_terms(blocks, start)
            return
        block = name in BLOCK_TAGS
        if block:
            self.flush()
        for c in node.children:
            self.walk(c)
        if block:
            self.flush()

    @staticmethod
    def mark_terms(blocks, start):
        for j in range(start, len(blocks)):
            if blocks[j][0] == "text":
                blocks[j] = ("term", blocks[j][1])


def see_also_links_only(div):
    """A PostgreSQL "See Also" section is skipped: it is a bare list of links to other reference
    pages ("COMMIT, ROLLBACK, START TRANSACTION, SAVEPOINT"), which as a chunk matches a query by
    command names alone. Fail if one ever holds more than its heading and links, so no prose is lost."""
    assert not div.find("div", class_=re.compile(r"^(refsect|sect)")), f"See Also {div.get('id')} has a subsection"
    rest = BeautifulSoup(str(div), "html.parser")
    for t in rest.find_all(["h2", "a"]):
        t.decompose()
    assert re.fullmatch(r"[\s,.;]*", rest.get_text()), f"See Also {div.get('id')} has text: {rest.get_text()!r}"


def html_blocks(html):
    """Text blocks of a Stack Exchange answer body and their definition-list entries."""
    w = Walker("sqlite", None)
    w.walk(BeautifulSoup(html, "html.parser"))
    w.flush()
    return [b for s in w.sections for b in s["blocks"]], [e for s in w.sections for e in s["ctx"]]


def split_block(kind, text, limit):
    """Split one block longer than limit: prose at sentence ends, code at line ends."""
    parts = re.split(r"(?<=[.!?])\s+", text) if kind != "code" else text.split("\n")
    parts = [q for p in parts for q in (p[k:k + limit] for k in range(0, max(len(p), 1), limit))]
    joiner = " " if kind != "code" else "\n"
    out, cur = [], ""
    for p in parts:
        if cur and len(cur) + len(joiner) + len(p) > limit:
            out.append(cur)
            cur = p
        else:
            cur = cur + joiner + p if cur else p
    if cur:
        out.append(cur)
    return [(kind, o) for o in out]


def render(kind, text):
    return f"```\n{text}\n```" if kind == "code" else text


def balanced(sizes, sep=0, limit=MAX_CHARS):
    """Group consecutive items into as few groups of at most limit characters as possible, of
    about equal size, so a long section does not end in a tiny leftover chunk.
    Returns a list of (first, last) item indexes, inclusive."""
    def greedy(target):
        groups, first, cur = [], 0, 0
        for i, n in enumerate(sizes):
            if i > first and (cur + sep + n > limit or cur + sep + n / 2 > target):
                groups.append((first, i - 1))
                first, cur = i, 0
            cur += (sep if i > first else 0) + n
        return groups + [(first, len(sizes) - 1)] if sizes else groups

    total = sum(sizes) + sep * (len(sizes) - 1)
    fewest = len(greedy(limit * 2))       # plain greedy fill: the fewest groups possible
    target = total / max(1, fewest)
    groups = greedy(target)
    while len(groups) > fewest:           # even split overshot by one group: loosen it
        target *= 1.05
        groups = greedy(target)
    return groups


def pack_blocks(blocks, ctx=None):
    """Join blocks into chunk texts of at most MAX_CHARS. With ctx (see Walker), a definition-list
    entry (its <dt> terms and its <dd>) stays in one chunk when it fits; a longer one is split
    on its own, and every chunk of it starts with its term (for a nested list, the outer term
    first), so a chunk that holds part of a description always names what it describes."""
    items = entry_tree(blocks, ctx or [()] * len(blocks))
    return ["\n\n".join(g) for g in pack_items(items, MAX_CHARS)]


def entry_tree(blocks, ctx):
    """Blocks as a list of (kind, text) items and {"items": [...]} entries, nested as in ctx."""
    root = []
    stack = [((), root)]
    for block, path in zip(blocks, ctx):
        while path[:len(stack[-1][0])] != stack[-1][0]:
            stack.pop()
        while len(stack[-1][0]) < len(path):
            entry = {"items": []}
            stack[-1][1].append(entry)
            stack.append((path[:len(stack[-1][0]) + 1], entry["items"]))
        stack[-1][1].append(block)
    return root


def flat(items):
    for it in items:
        if isinstance(it, dict):
            yield from flat(it["items"])
        else:
            yield render(*it)


def joined(strings):
    return sum(len(x) for x in strings) + 2 * (len(strings) - 1)


def pack_items(items, limit):
    """Groups (lists of rendered blocks) of at most limit characters each."""
    out, units = [], []   # units: lists of rendered blocks that stay in one group

    def close():
        if units:
            for a, b in balanced([joined(u) for u in units], sep=2, limit=limit):
                out.append([x for u in units[a:b + 1] for x in u])
            units.clear()

    def expand(items):   # an entry whose term is in another section is packed as plain blocks
        for it in items:
            if isinstance(it, dict) and not (it["items"] and isinstance(it["items"][0], tuple)
                                             and it["items"][0][0] == "term"):
                yield from expand(it["items"])
            else:
                yield it

    for it in expand(items):
        if isinstance(it, tuple):
            kind, text = it
            r = render(kind, text)
            if len(r) > limit:
                units.extend([render(*p)] for p in split_block(kind, text, limit - (len(r) - len(text))))
            else:
                units.append([r])
            continue
        whole = list(flat(it["items"]))
        if joined(whole) <= limit:
            units.append(whole)
            continue
        n = 0
        while isinstance(it["items"][n], tuple) and it["items"][n][0] == "term":
            n += 1
        terms = [render(*t) for t in it["items"][:n]]
        rest = limit - joined(terms) - 2
        assert rest >= 300, f"term too long to repeat: {terms[0][:60]!r}"
        close()
        out.extend(terms + g for g in pack_items(it["items"][n:], rest))
    close()
    return out


# ---------- docs ----------

def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]


def doc_chunks():
    log = read_log(RAW / "docs" / "_ingest_log.csv")
    for row in read_sources("doc"):
        if row["version"] == "all":   # license pages, kept for attribution only
            continue
        rel = doc_rel(row)
        path = RAW / "docs" / row["system"] / row["version"] / rel
        soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        if row["system"] == "postgresql":
            root = soup.find(id="docContent")
            for junk in root.select("div.navheader, div.navfooter, div.toc, a.id_link"):
                junk.decompose()
            page_title = clean(soup.title.get_text()).split(": ", 3)[-1]
            w = Walker("pg", page_title)
        else:
            root = soup.body
            for junk in root.select("div.nosearch"):
                junk.decompose()
            # Show/hide toggles of the syntax diagrams: each is a <p> holding only
            # <b>name:</b> and the button, which would leave stubs like "conflict-clause: hide".
            for btn in root.select("button[onclick^=hideorshow]"):
                p = btn.find_parent("p")
                assert p is not None and p.b is not None and clean(p.get_text(" ")) == \
                    clean(p.b.get_text(" ") + " " + btn.get_text(" ")), (rel, clean(p.get_text(" ")))
                p.decompose()
            page_title = clean(soup.title.get_text())
            w = Walker("sqlite", page_title)
        w.walk(root)
        w.flush()
        seen = set()
        for sec in w.sections:
            texts = pack_blocks(sec["blocks"], sec["ctx"])
            if not texts:
                continue
            anchor = sec["anchor"]
            key = anchor or slug(" ".join(sec["path"])) or "top"
            while key in seen:
                key += "+"
            seen.add(key)
            top = row["system"] == "postgresql" and sec is w.sections[1]
            url = row["url"] if anchor is None or top else f"{row['url']}#{anchor}"
            for i, text in enumerate(texts):
                yield record(
                    chunk_id=f"doc:{row['system']}:{row['version']}:{rel}#{key}:{i}",
                    source_type="doc", system=row["system"], version=row["version"],
                    title=page_title, section=" > ".join(p for p in sec["path"] if p),
                    url=url, path=path.relative_to(ROOT).as_posix(), anchor=anchor,
                    license=row["license"], fetched_at=log[row["url"]]["fetched_at_utc"], text=text)


# ---------- code ----------

def strip_c(src):
    """Blank out comments, string and char literals and preprocessor lines, keeping newlines."""
    out, i, n = [], 0, len(src)
    line_start = True
    while i < n:
        c = src[i]
        if line_start and c in " \t":
            out.append(c)
            i += 1
            continue
        if line_start and c == "#":
            while i < n and src[i] != "\n":   # preprocessor line, with backslash continuations
                if src[i] == "\\" and i + 1 < n and src[i + 1] == "\n":
                    out.append(" \n")
                    i += 2
                    continue
                out.append(" ")
                i += 1
            continue
        line_start = c == "\n"
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", src[i:j]))
            i = j
        elif src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            out.append(" " * (j + 1 - i))
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


FUNC_HEAD = re.compile(r"([A-Za-z_]\w*)\s*\((?:[^()]|\([^()]*\))*\)\s*$", re.S)


def c_units(lines):
    """Top-level units of a C file as (start, end, symbols), 1-based and inclusive.

    A function unit starts at the comment block right above its signature. Lines
    between functions (includes, types, globals) form units with no symbol.
    """
    src = "\n".join(lines)
    code = strip_c(src)
    assert len(code) == len(src)
    line_of = [0] * (len(code) + 1)
    ln = 1
    for i, ch in enumerate(code):
        line_of[i] = ln
        ln += ch == "\n"
    blank = [False] + [not l.strip() for l in lines]
    comment_only = [False] + [bool(o.strip()) and not c.strip() and not o.lstrip().startswith("#")
                              for o, c in zip(lines, code.split("\n"))]
    funcs, depth, last = [], 0, 0
    open_at = None
    for i, ch in enumerate(code):
        if ch == "{":
            if depth == 0:
                open_at = i
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, f"unbalanced braces at line {line_of[i]}"
            if depth == 0:
                head = code[last:open_at]
                m = FUNC_HEAD.search(head)
                if m and not re.match(r"\s*(typedef|struct|union|enum)\b", head) and "=" not in head:
                    first = last + len(head) - len(head.lstrip())
                    start = line_of[first]
                    while start > 1 and comment_only[start - 1]:
                        start -= 1
                    funcs.append((start, line_of[i], [m.group(1)]))
                last = i + 1
        elif ch == ";" and depth == 0:
            last = i + 1
    assert depth == 0, "unbalanced braces at end of file"
    units, pos = [], 1
    for start, end, syms in funcs:
        if start > pos and not all(blank[pos:start]):
            units.append((pos, start - 1, []))
        units.append((start, end, syms))
        pos = end + 1
    if pos <= len(lines) and not all(blank[pos:]):
        units.append((pos, len(lines), []))
    return units


def readme_units(lines):
    """Sections of a plain-text README: a heading is a line underlined with --- or ===."""
    heads = [i for i in range(len(lines) - 1)
             if lines[i].strip() and re.fullmatch(r"\s*[-=]{3,}\s*", lines[i + 1])]
    bounds = [0] + heads + [len(lines)]
    units = []
    for a, b in zip(bounds, bounds[1:]):
        if a < b and any(l.strip() for l in lines[a:b]):
            units.append((a + 1, b, [lines[a].strip()] if a in heads else []))
    return units


TCL_BANNER = re.compile(r"#\s*[-=*]{5,}")
TCL_NAME = re.compile(r"(?:do_\w+|proc)\s+(\S+)")


def tcl_units(lines):
    """Top-level statements of a Tcl test file, with the comment lines right above each one.

    Returns (units, group_starts). A banner comment (#----- or #=====) opens a new
    group of tests; group_starts[k] is True when unit k begins with one.
    """
    units, starts = [], []
    depth, start, banner, stmt = 0, None, False, None
    for i, line in enumerate(lines, 1):
        s = line.strip()
        if depth == 0 and stmt is None:
            if not s:
                continue
            if s.startswith("#"):
                if TCL_BANNER.match(s) and start is not None:   # comments above a banner stand alone
                    units.append((start, i - 1, []))
                    starts.append(banner)
                    start, banner = None, False
                if start is None:
                    start = i
                banner = banner or bool(TCL_BANNER.match(s))
                continue
            stmt = i
            start = start or i
        depth += len(re.findall(r"(?<!\\)\{", line)) - len(re.findall(r"(?<!\\)\}", line))
        if depth <= 0:
            m = TCL_NAME.match(lines[stmt - 1].strip())
            units.append((start, i, [m.group(1)] if m else []))
            starts.append(banner)
            depth, start, banner, stmt = 0, None, False, None
    if start is not None:
        units.append((start, len(lines), []))
        starts.append(banner)
    return units, starts


def text_of(lines, a, b):
    return "\n".join(lines[a - 1:b])


def trim(lines, a, b):
    """Drop blank lines at both ends of the range a..b."""
    while a < b and not lines[a - 1].strip():
        a += 1
    while b > a and not lines[b - 1].strip():
        b -= 1
    return a, b


def split_lines(lines, a, b):
    """Split lines a..b into about equal ranges of at most MAX_CHARS, cutting at blank lines
    where possible (a paragraph longer than MAX_CHARS is cut between lines)."""
    paras, start = [], a
    for i in range(a, b + 1):
        if not lines[i - 1].strip() or i == b:
            paras.append((start, i))
            start = i + 1
    items = []
    for x, y in paras:
        if len(text_of(lines, x, y)) > MAX_CHARS:
            items += [(k, k) for k in range(x, y + 1)]
        else:
            items.append((x, y))
    groups = balanced([len(text_of(lines, x, y)) for x, y in items], sep=1)
    return [trim(lines, items[g][0], items[h][1]) for g, h in groups]


def merge_tiny(lines, units, starts):
    """A unit under TINY_UNIT chars (a lone heading line, a stray #ifdef) joins the next unit,
    or the previous one at the end of a file."""
    out, out_starts, carry = [], [], None
    for (a, b, syms), g in zip(units, starts):
        if carry:
            a, syms, g = carry[0], carry[1] + [s for s in syms if s not in carry[1]], carry[2] or g
            carry = None
        if len(text_of(lines, a, b)) < TINY_UNIT:
            carry = (a, syms, g)
            continue
        out.append((a, b, syms))
        out_starts.append(g)
    if carry:
        if out:
            pa, _, psyms = out.pop()
            out.append((pa, units[-1][1], psyms + [s for s in carry[1] if s not in psyms]))
        else:
            out.append((carry[0], units[-1][1], carry[1]))
            out_starts.append(carry[2])
    return out, out_starts


def pack_units(lines, units, group_starts=None):
    """Turn units into (start, end, symbols) chunk ranges.

    Units over MAX_CHARS are split by lines. Runs of units under SMALL_UNIT share
    chunks of at most MAX_CHARS, but never across a test group banner.
    """
    units, starts = merge_tiny(lines, units, group_starts or [False] * len(units))
    out, run = [], []

    def flush():
        if run:
            nxt = [u[0] for u in run[1:]] + [run[-1][1] + 1]
            sizes = [len(text_of(lines, a, n - 1)) for (a, _, _), n in zip(run, nxt)]
            for g, h in balanced(sizes, sep=1):
                syms = []
                for _, _, s in run[g:h + 1]:
                    syms += [x for x in s if x not in syms]
                out.append((*trim(lines, run[g][0], run[h][1]), syms))
            run.clear()

    for (a, b, syms), new_group in zip(units, starts):
        size = len(text_of(lines, a, b))
        if new_group or size >= SMALL_UNIT:
            flush()
        if size > MAX_CHARS:
            out += [(x, y, syms) for x, y in split_lines(lines, a, b)]
        elif size >= SMALL_UNIT:
            out.append((*trim(lines, a, b), syms))
        else:
            run.append((a, b, syms))
    flush()
    return out


def code_chunks():
    with open(ROOT / "corpus" / "code_manifest.csv", newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    for m in manifest:
        path = RAW / "code" / m["system"] / m["version"] / m["path"]
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        groups = None
        if m["path"].endswith(".c"):
            units = c_units(lines)
        elif m["path"].endswith(".test"):
            units, groups = tcl_units(lines)
        else:
            units = readme_units(lines)
        repo = m["url"].split("/blob/")[0]
        for a, b, syms in pack_units(lines, units, groups):
            if not text_of(lines, a, b).strip():
                continue
            readme = not m["path"].endswith((".c", ".test"))
            yield record(
                chunk_id=f"code:{m['system']}:{m['version']}:{m['path']}:L{a}-L{b}",
                source_type="code", system=m["system"], version=m["version"], title=m["path"],
                section=(syms[0] if readme and syms else None),
                url=f"{repo}/blob/{m['commit']}/{m['path']}#L{a}-L{b}",
                path=path.relative_to(ROOT).as_posix(), line_start=a, line_end=b,
                symbols=[] if readme else syms,
                tag=m["tag"], commit=m["commit"],
                license="PostgreSQL License" if m["system"] == "postgresql" else "Public domain",
                text=text_of(lines, a, b))


# ---------- Stack Exchange ----------

VERSION_RES = [
    ("postgresql", re.compile(r"\b(?:postgres(?:ql)?|pg)\s*v?(\d{1,2}(?:\.\d{1,2})?)\b", re.I)),
    ("sqlite", re.compile(r"\bsqlite\s*v?(3(?:\.\d{1,2}){1,2})\b", re.I)),
]


def versions_mentioned(text):
    found = {f"{system} {m.group(1)}" for system, rx in VERSION_RES for m in rx.finditer(text)}
    return sorted(found)


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if ts else None


def indexed_answers():
    """(site, answer_id) of every answer in the curated list."""
    with open(SE_IDS, newline="", encoding="utf-8") as f:
        return {(r["site"], int(r["answer_id"])) for r in csv.DictReader(f)}


def se_chunks():
    keep = indexed_answers()
    path = RAW / "stackexchange" / "answers.jsonl"
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if (r["site"], r["answer_id"]) not in keep:
            continue
        blocks, ctx = html_blocks(r["body_html"])
        mentioned = versions_mentioned(r["question_title"] + " " + " ".join(t for _, t in blocks))
        for i, text in enumerate(pack_blocks(blocks, ctx)):
            yield record(
                chunk_id=f"se:{r['site']}:{r['answer_id']}:{i}", source_type="stackexchange",
                system=r["system"], version=None, title=r["question_title"], url=r["answer_url"],
                path=path.relative_to(ROOT).as_posix(), site=r["site"], question_id=r["question_id"],
                answer_id=r["answer_id"], score=r["score"], is_accepted=r["is_accepted"],
                author=r["author_name"], author_url=r["author_profile_url"],
                created=iso(r["creation_date"]), last_edited=iso(r["last_edit_date"]),
                versions_mentioned=mentioned, license=r["license"],
                fetched_at=r["fetched_at_utc"], text=text)


def write_chunks(path):
    """Write every chunk to path, one JSON object per line. Returns the count per source_type."""
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for gen in (doc_chunks(), code_chunks(), se_chunks()):
            for rec in gen:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[rec["source_type"]] = counts.get(rec["source_type"], 0) + 1
    return counts


def main():
    counts = write_chunks(OUT)
    print(f"wrote {sum(counts.values())} chunks to {OUT.relative_to(ROOT).as_posix()}: {counts}")


if __name__ == "__main__":
    main()
