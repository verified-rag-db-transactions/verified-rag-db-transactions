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
MARKER = pipeline.CITE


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
        text = re.sub(r"\s+([.!?,;:])", r"\1", re.sub(r"\s+", " ", MARKER.sub("", sentence))).strip(" -*\t")
        claims.append({"text": text, "_nums": nums,
                       "citations": [citation(by_n[n], text, question_system) for n in nums]})
        out.append(re.sub(r"\s+([.!?,;:])", r"\1", MARKER.sub("", sentence)).rstrip() + f" [{len(claims)}]")
    out.append(answer_text[pos:])
    return claims, "".join(out)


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


def to_eval_record(item_id, question, mode, result, latency_s=None):
    """mode: 'plain' or 'verify'. result: output of pipeline.answer or verifier.verified_answer."""
    v = result.get("verification")
    system = (v or {}).get("system") or verifier.detect_system(question)
    claims, answer = build_claims(result["answer"], result["sources"], system)
    if v:
        attempts = v["attempts"]
        attempt = attempts[min(v["final_attempt"], len(attempts) - 1)] if attempts else {}
        by_n = {s["n"]: s for s in result["sources"]}
        for c in claims:
            c["checks"] = claim_checks(c, attempt, by_n)
    else:
        for c in claims:
            c["checks"] = []
    for c in claims:
        c.pop("_nums")
    return {"item_id": item_id, "question": question, "mode": mode, "status": "ok", "answer": answer,
            "claims": claims, "conflicts": [], "retries": (v or {}).get("retries", 0),
            "cost": cost(result, latency_s), "error": None}


def failed_record(item_id, question, mode, error):
    return {"item_id": item_id, "question": question, "mode": mode, "status": "failed", "answer": "",
            "claims": [], "conflicts": [], "retries": 0,
            "cost": {"total_tokens": 0, "latency_s": 0.0, "gpu_seconds": 0.0, "llm_calls": 0},
            "error": f"{type(error).__name__}: {error}"}
