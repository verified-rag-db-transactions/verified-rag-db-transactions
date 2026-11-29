"""Plain retrieve -> answer pipeline behind the front end.

This is a placeholder until role B's pipeline (B1 baseline, B2 verifier) lands.
The front end only depends on the return shape of `answer`:

    {
      "answer": str,                  # text with [n] markers
      "citations": [chunk + {"n"}],   # sources the answer cites, in [n] order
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


def cited_numbers(text, n_sources):
    """Source numbers cited in the text, in first-seen order, ignoring numbers out of range."""
    seen = []
    for m in CITE.finditer(text):
        for part in m.group(1).split(","):
            n = int(part)
            if 1 <= n <= n_sources and n not in seen:
                seen.append(n)
    return seen


def answer(question, retriever, llm, k=6, system=None, max_tokens=512):
    t0 = time.perf_counter()
    hits = retriever.search(question, k=k, system=system)
    retrieval_s = time.perf_counter() - t0
    sources = [{**c, "n": i} for i, c in enumerate(hits, 1)]

    result = llm.chat(build_messages(question, sources), max_tokens=max_tokens)
    by_n = {s["n"]: s for s in sources}
    citations = [by_n[n] for n in cited_numbers(result.text, len(sources))]
    return {
        "answer": result.text,
        "citations": citations,
        "sources": sources,
        "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens},
        "timings": {"retrieval_s": retrieval_s, "llm_s": result.latency_s},
    }
