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


def precheck(answer_text, sources, system, version):
    """Issues found without an LLM: bad citations and cited sources about the wrong system or version."""
    issues = []
    cited = pipeline.cited_numbers(answer_text, len(sources))
    if not cited:
        issues.append("The draft cites no source.")
    for m in pipeline.CITE.finditer(answer_text):
        for part in m.group(1).split(","):
            if not 1 <= int(part) <= len(sources):
                issues.append(f"Citation [{part.strip()}] does not exist.")
    by_n = {s["n"]: s for s in sources}
    for n in cited:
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


def claim_issues(report):
    """Issues from the checker's JSON, or None if the report is unusable."""
    if not isinstance(report, dict) or not isinstance(report.get("claims"), list):
        return None
    issues = []
    for c in report["claims"]:
        if not isinstance(c, dict):
            continue
        reasons = [name for name in ("supported", "system_match", "engine_not_driver") if c.get(name) is False]
        if reasons:
            issues.append(f"Claim \"{str(c.get('claim', ''))[:160]}\" fails {', '.join(reasons)}: {c.get('reason', '')}")
    return issues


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
    """The 'Sources disagree' section appended to the answer, with both sides cited."""
    def cite(nums):
        return "[" + ", ".join(str(n) for n in nums) + "]"
    lines = [f"- {c['note'] + ': ' if c['note'] else ''}one side says {c['summary_a'].rstrip('.')} {cite(c['sources_a'])}; "
             f"the other says {c['summary_b'].rstrip('.')} {cite(c['sources_b'])}." for c in conflicts]
    return "\n\nSources disagree:\n" + "\n".join(lines)


def draft_messages(question, sources):
    # The reviewer's critique is deliberately NOT shown to the drafting call: a 7B model answers the critique
    # instead of the question. Feedback only steers the rewritten search query.
    return pipeline.build_messages(question, sources)


# ---------- the loop ----------

def verified_answer(question, retriever, llm, k=6, system=None, max_tokens=512,
                    max_retries=2, budget_s=90.0, detect_conflicts=True, clock=time.perf_counter):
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
        hits = retriever.search(query, k=k, system=sys_filter)
        steps.append({"step": "retrieve", "s": clock() - t0})
        return [{**c, "n": i} for i, c in enumerate(hits, 1)]

    detected, version = detect_system(question), detect_version(question)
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
        pre = precheck(draft, sources, sys_filter, version)

        claims, issues = [], list(pre)
        check_ok = True
        if cited:
            msgs = check_messages(question, draft, [s for s in sources if s["n"] in cited])
            report = parse_json(llm_step("check", msgs, 700))
            if claim_issues(report) is None:  # malformed JSON from the 7B model: ask once more
                report = parse_json(llm_step("check_retry", msgs, 700))
            found = claim_issues(report)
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
    if detect_conflicts and len(sources) >= 2:
        llm_times = [s["s"] for s in steps if s["step"] not in ("retrieve",)]
        estimate = 1.5 * (sum(llm_times) / len(llm_times)) if llm_times else 15.0
        if budget_s - (clock() - t_start) < estimate:
            conflict_check = "skipped_budget"
        else:
            found = parse_conflicts(parse_json(llm_step("conflict", conflict_messages(question, sources), 700)), len(sources))
            conflict_check = "bad_json" if found is None else "ran"
            conflicts = found or []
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
