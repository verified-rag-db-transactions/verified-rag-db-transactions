"""Plain retrieve -> answer pipeline behind the front end.

This is a placeholder until role B's pipeline (B1 baseline, B2 verifier) lands.
The front end only depends on the return shape of `answer`:

    {
      "answer": str,                  # text with [n] markers
      "citations": [chunk + {"n"}],   # sources the answer cites, in [n] order
      "invalid_citations": [int],     # cited numbers with no source, e.g. [12] of 6
      "sources": [chunk + {"n"}],     # every retrieved source shown to the LLM
      "usage": {"prompt_tokens", "completion_tokens"},
      "timings": {"retrieval_s", "llm_s"},
    }

Each chunk keeps the A4 fields (url, title, section, system, version, author, license, text, ...).
"""
import re
import time

SYSTEM_PROMPT = """You answer questions about transactions in PostgreSQL and SQLite.
Use only the numbered sources below. Cite every claim with its source number in square brackets, like [2].
Say which database system and version your answer applies to.
If the sources do not contain the answer, say that you cannot answer from the sources."""

CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# Fenced blocks (``` or ~~~, unterminated runs to the end) and inline `code` spans.
CODE = re.compile(r"(```|~~~)[\s\S]*?(?:\1|\Z)|`[^`\n]+`")


def mask_code(text):
    """Text with code blocks and inline code replaced by spaces, so offsets stay the same.

    Brackets inside code, like `a[1]` or SELECT arr[2], are not citations.
    """
    return CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def find_citations(text):
    """CITE matches outside code. Use this instead of CITE.finditer on the raw text."""
    return list(CITE.finditer(mask_code(text)))


def split_code(text):
    """[(is_code, segment), ...] covering the whole text in order."""
    parts, pos = [], 0
    for m in CODE.finditer(text):
        if m.start() > pos:
            parts.append((False, text[pos:m.start()]))
        parts.append((True, m.group(0)))
        pos = m.end()
    if pos < len(text):
        parts.append((False, text[pos:]))
    return parts


def source_label(c):
    """One-line description of a chunk, e.g. 'PostgreSQL 17 docs'."""
    system = {"postgresql": "PostgreSQL", "sqlite": "SQLite", "both": "PostgreSQL + SQLite"}.get(c["system"], c["system"])
    kind = {"doc": "docs", "code": "source code", "stackexchange": "Stack Exchange"}.get(c["source_type"], c["source_type"])
    return f"{system} {c['version']} {kind}" if c.get("version") else f"{system} {kind}"


def format_source(n, c):
    where = c.get("section") or ", ".join(c.get("symbols") or []) or ""
    head = f"[{n}] {source_label(c)} | {c['title']}" + (f" | {where}" if where and where != c["title"] else "")
    return f"{head}\n{c['text']}"


def build_messages(question, sources):
    context = "\n\n".join(format_source(s["n"], s) for s in sources)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{context}\n\nQuestion: {question}"},
    ]


def _numbers(text):
    for m in find_citations(text):
        for part in m.group(1).split(","):
            yield int(part)


def cited_numbers(text, n_sources):
    """Source numbers cited in the text (outside code), in first-seen order, ignoring numbers out of range."""
    seen = []
    for n in _numbers(text):
        if 1 <= n <= n_sources and n not in seen:
            seen.append(n)
    return seen


def invalid_numbers(text, n_sources):
    """Cited numbers that point at no source, e.g. [12] when there are 6 sources."""
    bad = []
    for n in _numbers(text):
        if not 1 <= n <= n_sources and n not in bad:
            bad.append(n)
    return bad


def answer(question, retriever, llm, k=6, system=None, version=None, max_tokens=512):
    """version: None, or a PostgreSQL major version ("13", "15", "17") to retrieve from."""
    t0 = time.perf_counter()
    hits = retriever.search(question, k=k, system=system, version=version)
    retrieval_s = time.perf_counter() - t0
    sources = [{**c, "n": i} for i, c in enumerate(hits, 1)]

    result = llm.chat(build_messages(question, sources), max_tokens=max_tokens)
    by_n = {s["n"]: s for s in sources}
    citations = [by_n[n] for n in cited_numbers(result.text, len(sources))]
    return {
        "answer": result.text,
        "citations": citations,
        "invalid_citations": invalid_numbers(result.text, len(sources)),
        "sources": sources,
        "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens},
        "timings": {"retrieval_s": retrieval_s, "llm_s": result.latency_s},
    }
