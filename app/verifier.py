"""Verified mode (B2): retrieve -> draft -> check -> retry or answer.

Same retriever, corpus and model as the plain mode in pipeline.py; the only addition is the check step.
`verified_answer` returns the same shape as `pipeline.answer` plus:

    "mode": "verified",
    "verification": {
        "status": "passed" | "failed_after_retries" | "unchecked",
        "attempts": [ {"query", "issues": [str], "claims": [...], "precheck": [str]} ],
        "retries": int, "system": str|None, "version": str|None, "budget_exhausted": bool,
    },
    "timings": {"retrieval_s", "llm_s", "total_s", "steps": [{"step", "s", ...}]}   # sums + per-step detail

`usage` and `timings["retrieval_s" | "llm_s"]` are sums over all steps, so telemetry.py works unchanged.
"""
import inspect
import json
import re
import time

import pipeline

PG_VERSIONS = {"13", "15", "17"}
PG_WORDS = re.compile(r"\b(postgres(?:ql)?|psql|pg_\w+|pgbouncer|psycopg2?|pg)\b", re.I)
SQLITE_WORDS = re.compile(r"\b(sqlite3?|pysqlite)\b", re.I)
PG_VERSION = re.compile(r"\b(?:postgres(?:ql)?|pg)\s*v?(\d{2})\b", re.I)

CHECK_PROMPT = """You are a strict fact checker for answers about database transactions in PostgreSQL and SQLite.
You get a question, a draft answer with [n] citations, and the cited sources.
List every factual claim in the draft and judge it against its cited sources only.
For each claim answer:
- supported: the cited source states it (not merely related text).
- system_match: the claim and its source describe the same database system (and version, if the question names one) as the question asks about.
- engine_not_driver: the claim describes the database engine itself, not behavior of a driver, ORM, library or client tool (for example Python's sqlite3 module, JDBC, psql settings).
Reply with JSON only, no prose:
{"claims": [{"claim": "...", "cites": [1], "supported": true, "system_match": true, "engine_not_driver": true, "reason": "one short sentence"}]}"""

REWRITE_PROMPT = """The search for a question about database transactions returned sources that could not support a correct answer.
Write ONE better search query (at most 20 words) that names the database system and the exact concept.
Reply with the query only."""


CONFLICT_PROMPT = """You compare numbered sources for a question about database transactions.
Report only real disagreements that matter for answering the question: one source says X, another says the opposite or a different value.
Typical cases: different versions (for example PostgreSQL 13 docs vs 17 docs), docs vs source code, docs vs a Stack Exchange answer, or behavior that depends on a setting.
Do NOT report sources about a different database system than the question asks about, sources that cover different topics, or sources that merely add detail.
Each side must list the source numbers that support it. A source cannot be on both sides.
Reply with JSON only. If there is no disagreement: {"conflicts": []}
Otherwise: {"conflicts": [{"summary_a": "what side A says", "sources_a": [1], "summary_b": "what side B says", "sources_b": [2], "note": "why they differ, e.g. PostgreSQL 13 docs vs 17 docs"}]}"""

MAX_CONFLICTS = 3

# Words that every transactions question contains; they cannot show that a changed sentence is relevant.
GENERIC = {"postgresql", "postgres", "sqlite", "transaction", "transactions", "default", "level", "isolation", "database",
           "does", "what", "when", "which", "whose", "have", "need", "with", "that", "this", "from", "into", "work",
           "works", "doc", "docs", "statement", "statements", "inside", "about", "there", "their", "using", "used"}
DOC_VERSION = re.compile(r"/docs/\d+/")


# ---------- deterministic pre-checks ----------

def detect_system(question):
    """'postgresql', 'sqlite' or None (neither named, or both named as in a comparison)."""
    pg, lite = bool(PG_WORDS.search(question)), bool(SQLITE_WORDS.search(question))
    if pg and not lite:
        return "postgresql"
    if lite and not pg:
        return "sqlite"
    return None


def detect_version(question):
    m = PG_VERSION.search(question)
    return m.group(1) if m and m.group(1) in PG_VERSIONS else None


# Check names as in the eval format; skip_checks switches one off for ablations.
CHECK_FIELD = {"support": "supported", "system_version": "system_match", "engine_vs_driver": "engine_not_driver"}


def precheck(answer_text, sources, system, version, skip_checks=()):
    """Issues found without an LLM: bad citations and cited sources about the wrong system or version."""
    issues = []
    cited = pipeline.cited_numbers(answer_text, len(sources))
    if not cited:
        issues.append("The draft cites no source.")
    for m in pipeline.find_citations(answer_text):
        for part in m.group(1).split(","):
            if not 1 <= int(part) <= len(sources):
                issues.append(f"Citation [{part.strip()}] does not exist.")
    by_n = {s["n"]: s for s in sources}
    for n in [] if "system_version" in skip_checks else cited:
        s = by_n[n]
        if system and s["system"] not in (system, "both"):
            issues.append(f"[{n}] is about {s['system']} but the question is about {system}.")
        elif version and system == "postgresql" and s["system"] == "postgresql" and s.get("version") not in (None, version):
            issues.append(f"[{n}] is PostgreSQL {s['version']} but the question names PostgreSQL {version}.")
    return issues


# ---------- LLM steps ----------

def parse_json(text):
    """First JSON object in the text, or None."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def check_messages(question, draft, cited_sources):
    context = "\n\n".join(pipeline.format_source(s["n"], s) for s in cited_sources)
    return [
        {"role": "system", "content": CHECK_PROMPT},
        {"role": "user", "content": f"Question: {question}\n\nDraft answer:\n{draft}\n\nCited sources:\n\n{context}"},
    ]


def claim_issues(report, skip_checks=()):
    """Issues from the checker's JSON, or None if the report is unusable. Fields of skipped checks are ignored."""
    if not isinstance(report, dict) or not isinstance(report.get("claims"), list):
        return None
    issues = []
    for c in report["claims"]:
        if not isinstance(c, dict):
            continue
        reasons = [name for name in CHECK_FIELD.values()
                   if name not in {CHECK_FIELD[k] for k in skip_checks} and c.get(name) is False]
        if reasons:
            issues.append(f"Claim \"{str(c.get('claim', ''))[:160]}\" fails {', '.join(reasons)}: {c.get('reason', '')}")
    return issues


def _norm(sentence):
    return re.sub(r"[`\s]+", " ", sentence).strip().lower()


def _sentences(text):
    """(normalized, display) pairs: the normalized form is for comparing, the display form keeps the original case."""
    out = []
    for p in re.split(r"(?<=[.!?])\s+|\n+", text):
        display = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[`\s]+", " ", p)).strip()
        if len(display) > 20:
            out.append((_norm(p), display))
    return out


def _summary(sentences, limit=450):
    """Whole sentences joined with '; ' up to the limit (the first one is cut at the limit if it is longer)."""
    text = ""
    for x in sentences:
        piece = x.rstrip(".!? ")
        if text and len(text) + len(piece) + 2 > limit:
            break
        text = text + "; " + piece if text else piece
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def _stems(text):
    """4-letter prefixes of the specific words in the text (crude stemming: lock/locking, privilege/privileges)."""
    return {w[:4] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in GENERIC}


def version_conflicts(question, sources, version=None):
    """Differences between versions of the same PostgreSQL doc section among the retrieved sources.

    No LLM: it compares the section text of the lowest and the highest version, keeps sentences that share at
    least two specific words with the question, and reports them as two sides. Skipped when the question names a version.
    """
    if version:
        return []
    groups = {}
    for s in sources:
        if s["source_type"] == "doc" and s["system"] == "postgresql" and s.get("version"):
            groups.setdefault(DOC_VERSION.sub("/docs/*/", s["url"]), []).append(s)
    q = _stems(question)
    out = []
    for members in groups.values():
        versions = sorted({m["version"] for m in members}, key=int)
        if len(versions) < 2:
            continue
        lo, hi = versions[0], versions[-1]
        low = [m for m in members if m["version"] == lo]
        high = [m for m in members if m["version"] == hi]
        a, b = _sentences(" ".join(m["text"] for m in low)), _sentences(" ".join(m["text"] for m in high))
        norm_a, norm_b = [n for n, _ in a], [n for n, _ in b]
        for m in members:  # a middle version joins the side whose text it matches exactly
            if m["version"] not in (lo, hi):
                own = [n for n, _ in _sentences(m["text"])]
                (low if own == norm_a else high if own == norm_b else []).append(m)
        score = lambda pair: -len(_stems(pair[0]) & q)
        only_a = sorted((p for p in a if p[0] not in norm_b and len(_stems(p[0]) & q) >= 2), key=score)
        only_b = sorted((p for p in b if p[0] not in norm_a and len(_stems(p[0]) & q) >= 2), key=score)
        if not only_a and not only_b:
            continue
        out.append({
            "summary_a": _summary([d for _, d in only_a[:2]]) if only_a else f"the PostgreSQL {lo} docs do not say this",
            "sources_a": [m["n"] for m in low],
            "summary_b": _summary([d for _, d in only_b[:2]]) if only_b else f"the PostgreSQL {hi} docs do not say this",
            "sources_b": [m["n"] for m in high],
            "note": f"PostgreSQL {lo} docs vs {hi} docs",
        })
    return out[:MAX_CONFLICTS]


def conflict_messages(question, sources):
    context = "\n\n".join(pipeline.format_source(s["n"], s) for s in sources)
    return [{"role": "system", "content": CONFLICT_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nSources:\n\n{context}"}]


def parse_conflicts(report, n_sources):
    """Valid conflicts from the checker's JSON (bad entries dropped), or None if the report is unusable."""
    if not isinstance(report, dict) or not isinstance(report.get("conflicts"), list):
        return None
    out = []
    for c in report["conflicts"]:
        try:
            a = sorted({int(n) for n in c["sources_a"] if 1 <= int(n) <= n_sources})
            b = sorted({int(n) for n in c["sources_b"] if 1 <= int(n) <= n_sources})
            sa, sb = str(c["summary_a"]).strip(), str(c["summary_b"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if not a or not b or set(a) & set(b) or not sa or not sb:
            continue
        out.append({"summary_a": sa, "sources_a": a, "summary_b": sb, "sources_b": b,
                    "note": str(c.get("note", "")).strip()})
    return out[:MAX_CONFLICTS]


def conflict_text(conflicts):
    """The 'Sources disagree' section appended to the answer: one line per side, each with its citations."""
    def cite(nums):
        return "[" + ", ".join(str(n) for n in nums) + "]"
    lines = []
    for c in conflicts:
        lines.append(f"- {c['note']}:" if c["note"] else "- The sources disagree:")
        lines.append(f"  - Side A: {c['summary_a'].rstrip('.')} {cite(c['sources_a'])}.")
        lines.append(f"  - Side B: {c['summary_b'].rstrip('.')} {cite(c['sources_b'])}.")
    return "\n\nSources disagree:\n" + "\n".join(lines)


def draft_messages(question, sources):
    # The reviewer's critique is deliberately NOT shown to the drafting call: a 7B model answers the critique
    # instead of the question. Feedback only steers the rewritten search query.
    return pipeline.build_messages(question, sources)


# ---------- the loop ----------

def verified_answer(question, retriever, llm, k=6, system=None, max_tokens=512,
                    max_retries=2, budget_s=90.0, detect_conflicts=True, llm_conflicts=False, clock=time.perf_counter,
                    version=None, skip_checks=()):
    """version: PostgreSQL version (13, 15 or 17) to retrieve and check against; default: the one named in the question.
    skip_checks: ablation, names from CHECK_FIELD ("support", "system_version", "engine_vs_driver"). A skipped check
    does not fail a claim or trigger a retry (system_version also skips the rule-based system/version pre-check). The
    checker prompt and the LLM calls stay the same, so the cost is comparable. detect_conflicts=False drops the conflict check."""
    unknown = set(skip_checks) - set(CHECK_FIELD)
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}; choose from {sorted(CHECK_FIELD)}")
    t_start = clock()
    steps, usage = [], {"prompt_tokens": 0, "completion_tokens": 0}

    def llm_step(name, messages, tokens):
        r = llm.chat(messages, max_tokens=tokens)
        steps.append({"step": name, "s": r.latency_s, "prompt_tokens": r.prompt_tokens,
                      "completion_tokens": r.completion_tokens})
        usage["prompt_tokens"] += r.prompt_tokens
        usage["completion_tokens"] += r.completion_tokens
        return r.text

    def retrieve(query):
        t0 = clock()
        kw = {"version": version} if version and sys_filter == "postgresql" and takes_version else {}
        hits = retriever.search(query, k=k, system=sys_filter, **kw)
        steps.append({"step": "retrieve", "s": clock() - t0})
        return [{**c, "n": i} for i, c in enumerate(hits, 1)]

    detected = detect_system(question)
    version = str(version) if version is not None else detect_version(question)
    takes_version = "version" in inspect.signature(retriever.search).parameters
    sys_filter = system or detected
    query, prev_ids, same_sources = question, None, False
    attempts, best = [], None
    status, exhausted = "failed_after_retries", False

    for attempt in range(max_retries + 1):
        loop_start = clock()
        sources = retrieve(query)
        ids = [s["chunk_id"] for s in sources]
        if attempt and ids == prev_ids:
            same_sources = True  # the rewrite found nothing new, so another draft cannot change the verdict
            break
        prev_ids = ids
        draft = llm_step("draft", draft_messages(question, sources), max_tokens)
        cited = pipeline.cited_numbers(draft, len(sources))
        pre = precheck(draft, sources, sys_filter, version, skip_checks)

        claims, issues = [], list(pre)
        check_ok = True
        if cited:
            msgs = check_messages(question, draft, [s for s in sources if s["n"] in cited])
            report = parse_json(llm_step("check", msgs, 700))
            if claim_issues(report, skip_checks) is None:  # malformed JSON from the 7B model: ask once more
                report = parse_json(llm_step("check_retry", msgs, 700))
            found = claim_issues(report, skip_checks)
            if found is None:
                check_ok = False
            else:
                issues += found
                claims = report["claims"]
        attempts.append({"query": query, "precheck": pre, "issues": issues, "claims": claims, "check_ok": check_ok})
        record = {"draft": draft, "sources": sources, "issues": issues, "attempt": len(attempts) - 1}
        if best is None or len(issues) < len(best["issues"]):
            best = record

        if not issues:
            best, status = record, ("passed" if check_ok else "unchecked")
            break
        if attempt == max_retries:
            break
        # Retry only if another loop of the same length still fits in the budget.
        if (clock() - t_start) + (clock() - loop_start) * 1.2 > budget_s:
            exhausted = True
            break
        query = llm_step("rewrite", [
            {"role": "system", "content": REWRITE_PROMPT},
            {"role": "user", "content": f"Question: {question}\nProblems found:\n- " + "\n- ".join(issues[:4])},
        ], 60).strip().strip('"') or question

    text, sources = best["draft"], best["sources"]
    conflicts, conflict_check = [], "off"
    if detect_conflicts:
        conflicts, conflict_check = version_conflicts(question, sources, version), "ran"
        if llm_conflicts and len(sources) >= 2:
            # Optional and off by default: on our first tests the 7B model missed real version differences and invented others.
            llm_times = [s["s"] for s in steps if s["step"] != "retrieve"]
            estimate = 1.5 * (sum(llm_times) / len(llm_times)) if llm_times else 15.0
            if budget_s - (clock() - t_start) < estimate:
                conflict_check = "skipped_budget"
            else:
                found = parse_conflicts(parse_json(llm_step("conflict", conflict_messages(question, sources), 700)), len(sources))
                conflict_check = "bad_json" if found is None else "ran"
                conflicts = (conflicts + (found or []))[:MAX_CONFLICTS]
    if conflicts:
        text += conflict_text(conflicts)
    if status == "unchecked":
        text += "\n\nNot verified: the checker returned no usable result for this answer."
    elif status != "passed" and best["issues"]:
        text += "\n\nNot fully verified: " + "; ".join(i.split(":")[0][:120] for i in best["issues"][:3])
    by_n = {s["n"]: s for s in sources}
    total_s = clock() - t_start
    return {
        "mode": "verified",
        "answer": text,
        "citations": [by_n[n] for n in pipeline.cited_numbers(text, len(sources))],
        "conflicts": conflicts,
        "sources": sources,
        "usage": usage,
        "timings": {
            "retrieval_s": sum(s["s"] for s in steps if s["step"] == "retrieve"),
            "llm_s": sum(s["s"] for s in steps if s["step"] != "retrieve"),
            "total_s": total_s,
            "steps": steps,
        },
        "verification": {"status": status, "attempts": attempts, "retries": max(len(attempts) - 1, 0),
                         "system": sys_filter, "version": version, "budget_exhausted": exhausted, "stopped_same_sources": same_sources,
                         "final_attempt": best["attempt"], "conflict_check": conflict_check},
    }
