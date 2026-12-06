"""Markdown helpers for the front end: citation links, $ escaping, code languages.

Kept free of Streamlit calls so they can be tested offline.
"""
import re

import pipeline

CODE_LANGUAGES = {".c": "c", ".h": "c", ".test": "tcl", ".tcl": "tcl", ".sql": "sql", ".py": "python"}


def escape_dollars(text):
    """st.markdown reads $...$ as LaTeX; escape $ outside code so `$1` and prices render as typed."""
    return "".join(seg if is_code else seg.replace("$", "\\$") for is_code, seg in pipeline.split_code(text))


def linkify(answer, sources):
    """Turn [n] and [n, m] outside code into markdown links to each source.

    Numbers with no source are struck through and flagged as invalid.
    """
    by_n = {s["n"]: s for s in sources}

    def repl(m):
        parts = []
        for part in m.group(1).split(","):
            n = int(part)
            s = by_n.get(n)
            if s:
                parts.append(f"[\\[{n}\\]]({s['url']} \"{source_tooltip(s)}\")")
            else:
                parts.append(f":red[~~\\[{n}\\]~~]")
        return "".join(parts)

    out, pos = [], 0
    for m in pipeline.find_citations(answer):  # offsets match the original text
        out.append(escape_dollars(answer[pos:m.start()]))
        out.append(repl(m))
        pos = m.end()
    out.append(escape_dollars(answer[pos:]))
    return "".join(out)


def source_tooltip(s):
    return re.sub(r'["\n]', " ", f"{pipeline.source_label(s)}: {s['title']}")


def code_language(s):
    name = (s.get("title") or "").lower()
    for ext, lang in CODE_LANGUAGES.items():
        if name.endswith(ext):
            return lang
    return "text"  # READMEs and anything else


CHECKS = ("supported", "system_match", "engine_not_driver")


def verification_summary(v):
    """(level, message) for the banner above a verified answer: level is "success" or "warning"."""
    retries = v.get("retries") or 0
    after = f" after {retries} retr{'y' if retries == 1 else 'ies'}" if retries else ""
    if v.get("status") == "passed":
        return "success", f"Verified: every cited claim passed the checks{after}."
    if v.get("status") == "unchecked":
        return "warning", "Not verified: the checker returned no usable result for this answer."
    why = ("the time budget ran out" if v.get("budget_exhausted")
           else "a rewritten search found the same passages" if v.get("stopped_same_sources")
           else "the retries ran out")
    return "warning", f"Not fully verified: some claims still failed the checks{after} ({why}). The failed claims are listed below."


def claim_rows(claims):
    """One row per checked claim for the details table."""
    rows = []
    for c in claims or []:
        if not isinstance(c, dict):
            continue
        rows.append({"claim": str(c.get("claim", "")), "cites": ", ".join(f"[{n}]" for n in c.get("cites") or []),
                     **{k: ("✅" if c.get(k) is True else "❌" if c.get(k) is False else "?") for k in CHECKS},
                     "reason": str(c.get("reason", ""))})
    return rows
