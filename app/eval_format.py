"""Adapter: pipeline / verifier output -> one record in the eval harness format (Norah's answer_format.md, C4).

    record = to_eval_record(item_id, question, mode, result)     # result from pipeline.answer or verified_answer
    record = failed_record(item_id, question, mode, error)

The answer is split into claims (sentences with at least one [n] marker). In the returned answer, [n] is
renumbered to point at claims[n-1]. Each claim's citations carry a verbatim excerpt of the cited chunk with
character offsets. `checks` come from the verifier's final attempt and are empty in plain mode.
"""
import re

import pipeline
import verifier

SENTENCE = re.compile(r"[^\n]+")
SEGMENT = re.compile(r"\S[^\n]*?(?:[.!?](?=\s)|$)", re.M)
WORD = re.compile(r"[a-z0-9_]+")
SOURCE_TYPE = {"doc": "doc", "code": "code", "stackexchange": "answer"}


def strip_citations(text):
    """Text without [n] markers; brackets inside code stay (see pipeline.find_citations)."""
    for m in reversed(pipeline.find_citations(text)):
        text = text[:m.start()] + text[m.end():]
    return text


def words(text):
    return set(WORD.findall(text.lower()))


def split_sentences(text):
    """(start, end) spans of sentences, splitting on line breaks and on '. ' boundaries."""
    spans = []
    for line in SENTENCE.finditer(text):
        for seg in SEGMENT.finditer(line.group(0)):
            spans.append((line.start() + seg.start(), line.start() + seg.end()))
    return spans


def best_excerpt(claim_text, chunk_text):
    """Verbatim sentence of the chunk that shares the most words with the claim: (excerpt, start, end)."""
    cw = words(claim_text)
    best = None
    for a, b in split_sentences(chunk_text):
        score = len(cw & words(chunk_text[a:b]))
        if best is None or score > best[0]:
            best = (score, a, b)
    if best is None:
        return chunk_text[:300], 0, min(len(chunk_text), 300)
    _, a, b = best
    return chunk_text[a:b], a, b


def sqlite_minor(version):
    return ".".join(str(version).split(".")[:2]) if version else None


def citation(chunk, claim_text, question_system):
    """One citation; the excerpt is the best-matching sentence unless apply_quotes later swaps in an LLM quote."""
    system = chunk["system"]
    if system == "both":  # the eval format only allows postgresql | sqlite
        system = question_system or "postgresql"
    excerpt, start, end = best_excerpt(claim_text, chunk["text"])
    version = chunk.get("version")
    return {
        "chunk_id": chunk["chunk_id"], "url": chunk["url"], "title": chunk["title"],
        "excerpt": excerpt, "start": start, "end": end,
        "source_type": SOURCE_TYPE.get(chunk["source_type"], chunk["source_type"]),
        "system": system,
        "version": sqlite_minor(version) if system == "sqlite" else version,
        "author": chunk.get("author"),
    }


def build_claims(answer_text, sources, question_system):
    """Claims from cited sentences, plus the answer text with [n] renumbered to claim numbers."""
    by_n = {s["n"]: s for s in sources}
    claims, out, pos = [], [], 0
    for a, b in split_sentences(answer_text):
        sentence = answer_text[a:b]
        nums = [n for n in pipeline.cited_numbers(sentence, len(sources))]
        out.append(answer_text[pos:a])
        pos = b
        if not nums:
            out.append(sentence)
            continue
        text = re.sub(r"\s+([.!?,;:])", r"\1", re.sub(r"\s+", " ", strip_citations(sentence))).strip(" -*\t")
        claims.append({"text": text, "_nums": nums,
                       "citations": [{**citation(by_n[n], text, question_system), "_n": n} for n in nums]})
        out.append(re.sub(r"\s+([.!?,;:])", r"\1", strip_citations(sentence)).rstrip() + f" [{len(claims)}]")
    out.append(answer_text[pos:])
    return claims, "".join(out)


QUOTE_PROMPT = """You pick supporting quotes for the claims of an answer.
For each claim and each source it cites, copy ONE span from that source, word for word, that states what the claim says.
Copy exactly: do not paraphrase, fix typos, add or drop words, or join separate parts of the source.
If the source does not support the claim, use an empty string.
If a source covers both PostgreSQL and SQLite, quote only the part about {system}.
Reply with JSON only: {{"quotes": [{{"claim": 1, "source": 2, "quote": "..."}}]}}"""


def quote_messages(claims, sources, system):
    cited = sorted({n for c in claims for n in c["_nums"]})
    by_n = {s["n"]: s for s in sources}
    src = "\n\n".join(f"[{n}]\n{by_n[n]['text']}" for n in cited)
    cl = "\n".join(f"{i}. {c['text']} (cites {', '.join(f'[{n}]' for n in c['_nums'])})" for i, c in enumerate(claims, 1))
    return [{"role": "system", "content": QUOTE_PROMPT.format(system=system or "the system the question asks about")},
            {"role": "user", "content": f"Sources:\n\n{src}\n\nClaims:\n{cl}"}]


def parse_quotes(text):
    report = verifier.parse_json(text)
    return report.get("quotes") if isinstance(report, dict) else None


def find_verbatim(quote, text):
    """(start, end) of the quote in text, ignoring differences in whitespace, or None."""
    quote = quote.strip()
    if len(quote) < 15:
        return None
    i = text.find(quote)
    if i >= 0:
        return i, i + len(quote)
    m = re.search(r"\s+".join(re.escape(w) for w in quote.split()), text)
    return (m.start(), m.end()) if m else None


def apply_quotes(claims, sources, quotes):
    """Replace a citation's excerpt with the LLM's quote when that quote is verbatim in the chunk. Returns the count used."""
    by_n = {s["n"]: s for s in sources}
    used = 0
    for q in quotes if isinstance(quotes, list) else []:
        try:
            claim = claims[int(q["claim"]) - 1]
            cit = next(c for c in claim["citations"] if c["_n"] == int(q["source"]))
        except (KeyError, TypeError, ValueError, IndexError, StopIteration):
            continue
        span = find_verbatim(str(q.get("quote", "")), by_n[cit["_n"]]["text"])
        if span:
            text = by_n[cit["_n"]]["text"]
            cit["start"], cit["end"], cit["excerpt"] = span[0], span[1], text[span[0]:span[1]]
            used += 1
    return used


def claim_checks(claim, attempt, sources_by_n):
    """Checks for one claim from the verifier's final attempt (empty if nothing was checked)."""
    nums = set(claim["_nums"])
    pre_bad = [i for i in attempt.get("precheck", []) if (m := re.match(r"\[(\d+)\]", i)) and int(m.group(1)) in nums]
    matched = [c for c in attempt.get("claims", []) if isinstance(c, dict) and nums & set(c.get("cites") or [])]
    cw = words(claim["text"])
    matched.sort(key=lambda c: -len(cw & words(str(c.get("claim", "")))))
    top = matched[:1]

    def flag(name):
        vals = [c.get(name) for c in top if name in c]
        return None if not vals else vals[0] is not False

    checks = []
    if flag("supported") is not None:
        checks.append({"check": "support", "passed": flag("supported"), "reason": str(top[0].get("reason", ""))[:200]})
    sv = flag("system_match")
    if sv is not None or pre_bad:
        passed = (sv is not False) and not pre_bad
        checks.append({"check": "system_version", "passed": passed,
                       "reason": pre_bad[0] if pre_bad else str(top[0].get("reason", ""))[:200]})
    ed = flag("engine_not_driver")
    if ed is not None:
        checks.append({"check": "engine_vs_driver", "passed": ed, "reason": str(top[0].get("reason", ""))[:200]})
    return checks


def cost(result, latency_s=None):
    t = result.get("timings", {})
    steps = t.get("steps")
    llm_s = t.get("llm_s", 0.0)
    calls = sum(1 for s in steps if s["step"] != "retrieve") if steps else 1
    u = result.get("usage", {})
    return {"total_tokens": u.get("prompt_tokens", 0) + u.get("completion_tokens", 0),
            "latency_s": round(latency_s if latency_s is not None else t.get("total_s", t.get("retrieval_s", 0) + llm_s), 3),
            "gpu_seconds": round(llm_s, 3), "llm_calls": calls}


def to_eval_record(item_id, question, mode, result, latency_s=None, llm=None, question_system=None):
    """mode: 'plain' or 'verify'. result: output of pipeline.answer or verifier.verified_answer.

    llm: if given, one extra call asks it to quote the supporting span for each citation. A quote is used only if it is
    verbatim in the chunk; otherwise the excerpt stays the best-matching sentence. The call's tokens and time are added to `cost`.
    question_system: 'postgresql' or 'sqlite' (from the eval item); used for chunks tagged 'both'.
    """
    v = result.get("verification")
    system = question_system or (v or {}).get("system") or verifier.detect_system(question)
    claims, answer = build_claims(result["answer"], result["sources"], system)
    quote_cost = None
    if llm is not None and claims:
        try:
            r = llm.chat(quote_messages(claims, result["sources"], system), max_tokens=900)
            apply_quotes(claims, result["sources"], (parse_quotes(r.text)))
            quote_cost = r
        except Exception:  # the quote step is optional: keep the sentence excerpts
            quote_cost = None
    if v:
        attempts = v["attempts"]
        attempt = attempts[min(v["final_attempt"], len(attempts) - 1)] if attempts else {}
        by_n = {s["n"]: s for s in result["sources"]}
        in_conflict = {n for cf in result.get("conflicts", []) for n in cf["sources_a"] + cf["sources_b"]}
        for c in claims:
            c["checks"] = claim_checks(c, attempt, by_n)
            if v.get("conflict_check") == "ran":
                hit = in_conflict & set(c["_nums"])
                note = next((cf["note"] for cf in result["conflicts"] if (set(cf["sources_a"]) | set(cf["sources_b"])) & hit), "")
                c["checks"].append({"check": "conflict", "passed": not hit,
                                    "reason": (note or "cites sources that disagree") if hit else "no disagreement among the sources"})
    else:
        for c in claims:
            c["checks"] = []
    for c in claims:
        c.pop("_nums")
        for cit in c["citations"]:
            cit.pop("_n")
    cst = cost(result, latency_s)
    if quote_cost is not None:
        cst["total_tokens"] += quote_cost.prompt_tokens + quote_cost.completion_tokens
        cst["latency_s"] = round(cst["latency_s"] + quote_cost.latency_s, 3)
        cst["gpu_seconds"] = round(cst["gpu_seconds"] + quote_cost.latency_s, 3)
        cst["llm_calls"] += 1
    by_n = {s["n"]: s for s in result["sources"]}
    conflicts = [{"claim": f"{cf['summary_a']} vs. {cf['summary_b']}",
                  "side_a": [citation(by_n[n], cf["summary_a"], system) for n in cf["sources_a"]],
                  "side_b": [citation(by_n[n], cf["summary_b"], system) for n in cf["sources_b"]],
                  "note": cf["note"]} for cf in result.get("conflicts", [])]
    return {"item_id": item_id, "question": question, "mode": mode, "status": "ok", "answer": answer,
            "claims": claims, "conflicts": conflicts, "retries": (v or {}).get("retries", 0),
            "cost": cst, "error": None}


def failed_record(item_id, question, mode, error):
    return {"item_id": item_id, "question": question, "mode": mode, "status": "failed", "answer": "",
            "claims": [], "conflicts": [], "retries": 0,
            "cost": {"total_tokens": 0, "latency_s": 0.0, "gpu_seconds": 0.0, "llm_calls": 0},
            "error": f"{type(error).__name__}: {error}"}
