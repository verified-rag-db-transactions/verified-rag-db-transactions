"""Offline tests for the eval-format adapter (answer_format.md)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_format  # noqa: E402
import pipeline  # noqa: E402
import verifier  # noqa: E402
from retrieval import BM25Retriever  # noqa: E402
from test_app import CHUNKS, FakeLLM, chunk  # noqa: E402
from test_verifier import BAD, GOOD, ScriptedLLM  # noqa: E402

Q = "What is the default isolation level in PostgreSQL?"
CHUNK_TEXT = {c["chunk_id"]: c["text"] for c in CHUNKS}


def verified(*replies):
    return verifier.verified_answer(Q, BM25Retriever(CHUNKS), ScriptedLLM(*replies), k=3, detect_conflicts=False)


def test_claims_are_renumbered_and_excerpts_are_verbatim():
    out = verified("Read Committed is the default [1]. Isolation is discussed [2].", GOOD)
    rec = eval_format.to_eval_record("q1", Q, "verify", out)
    assert rec["status"] == "ok" and rec["mode"] == "verify" and rec["error"] is None
    assert [c["text"] for c in rec["claims"]] == ["Read Committed is the default.", "Isolation is discussed."]
    assert rec["answer"].count("[1]") == 1 and rec["answer"].count("[2]") == 1
    for claim in rec["claims"]:
        assert claim["citations"]
        for cit in claim["citations"]:
            assert CHUNK_TEXT[cit["chunk_id"]][cit["start"]:cit["end"]] == cit["excerpt"]


def test_uncited_sentences_stay_in_answer_but_are_not_claims():
    rec = eval_format.to_eval_record("q", Q, "plain", pipeline.answer(Q, BM25Retriever(CHUNKS), FakeLLM(
        "Read Committed is the default [1].\nThis is general advice.\nIsolation is discussed [2]."), k=4))
    assert [c["text"] for c in rec["claims"]] == ["Read Committed is the default.", "Isolation is discussed."]
    assert "This is general advice." in rec["answer"] and "[3]" not in rec["answer"]
    assert all(c["checks"] == [] for c in rec["claims"]) and rec["retries"] == 0


def test_checks_map_to_harness_names():
    out = verified("Read Committed is the default [1].", GOOD)
    checks = eval_format.to_eval_record("q", Q, "verify", out)["claims"][0]["checks"]
    assert [c["check"] for c in checks] == ["support", "system_version", "engine_vs_driver"]
    assert all(c["passed"] for c in checks)


def test_failed_check_is_reported_per_claim():
    out = verified("Wrong [1].", BAD, "write-ahead logging durable commits", "Wrong [1].", BAD,
                   "logging durable", "Wrong [1].", BAD)
    rec = eval_format.to_eval_record("q", Q, "verify", out)
    support = [c for c in rec["claims"][0]["checks"] if c["check"] == "support"][0]
    assert support["passed"] is False and "not in source" in support["reason"]


def test_wrong_system_citation_fails_system_version():
    out = {"answer": "Serializable [1].", "sources": [{**CHUNKS[1], "n": 1}], "usage": {"prompt_tokens": 1, "completion_tokens": 1},
           "timings": {"retrieval_s": 0, "llm_s": 1.0, "steps": [{"step": "draft", "s": 1.0}]},
           "verification": {"status": "failed_after_retries", "system": "postgresql", "retries": 0, "final_attempt": 0,
                            "attempts": [{"precheck": ["[1] is about sqlite but the question is about postgresql."], "claims": []}]}}
    checks = eval_format.to_eval_record("q", Q, "verify", out)["claims"][0]["checks"]
    assert checks == [{"check": "system_version", "passed": False,
                       "reason": "[1] is about sqlite but the question is about postgresql."}]


def test_source_type_system_and_version_mapping():
    se = chunk("se1", "both", "Some answer text.", source_type="stackexchange", version=None, author="Bob")
    lite = chunk("sq", "sqlite", "A SQLite fact.", source_type="doc", version="3.54.1")
    cit = eval_format.citation(se, "answer", "sqlite")
    assert (cit["source_type"], cit["system"], cit["version"], cit["author"]) == ("answer", "sqlite", None, "Bob")
    assert eval_format.citation(lite, "fact", None)["version"] == "3.54"


def test_cost_sums_calls_tokens_and_gpu_time():
    out = verified("Read Committed is the default [1].", GOOD)
    cost = eval_format.to_eval_record("q", Q, "verify", out)["cost"]
    assert cost == {"total_tokens": 220, "latency_s": cost["latency_s"], "gpu_seconds": 2.0, "llm_calls": 2}


def test_failed_record_and_json_roundtrip():
    rec = eval_format.failed_record("q", Q, "verify", TimeoutError("cold start"))
    assert rec["status"] == "failed" and rec["error"] == "TimeoutError: cold start" and rec["claims"] == []
    ok = eval_format.to_eval_record("q", Q, "verify", verified("Read Committed [1].", GOOD))
    assert json.loads(json.dumps(ok)) == ok


def quote_llm(*quotes):
    """LLM that answers the quote step with the given (claim, source, quote) triples."""
    body = json.dumps({"quotes": [{"claim": c, "source": n, "quote": q} for c, n, q in quotes]})
    return ScriptedLLM(body)


def plain_result(text):
    return pipeline.answer(Q, BM25Retriever(CHUNKS), FakeLLM(text), k=3)


def test_verbatim_llm_quote_replaces_sentence_excerpt():
    res = plain_result("Read Committed is the default [1].")
    first = res["sources"][0]
    quote = first["text"][:30].strip()
    rec = eval_format.to_eval_record("q", Q, "plain", res, llm=quote_llm((1, 1, quote)))
    cit = rec["claims"][0]["citations"][0]
    assert cit["excerpt"] == quote and first["text"][cit["start"]:cit["end"]] == quote
    base = eval_format.to_eval_record("q", Q, "plain", res)["cost"]
    assert rec["cost"]["llm_calls"] == base["llm_calls"] + 1
    assert rec["cost"]["total_tokens"] == base["total_tokens"] + 110  # the scripted quote call: 100 + 10 tokens
    assert rec["cost"]["gpu_seconds"] == base["gpu_seconds"] + 1.0


def test_paraphrased_quote_is_rejected_and_sentence_excerpt_kept():
    res = plain_result("Read Committed is the default [1].")
    plain = eval_format.to_eval_record("q", Q, "plain", res)
    fake = eval_format.to_eval_record("q", Q, "plain", res, llm=quote_llm((1, 1, "Read Committed is what PostgreSQL uses by default.")))
    assert fake["claims"][0]["citations"][0] == plain["claims"][0]["citations"][0]


def test_quote_matching_ignores_whitespace_differences():
    text = "Read Committed   is the default\nisolation level in PostgreSQL."
    a, b = eval_format.find_verbatim("Read Committed is the default isolation level", text)
    assert text[a:b] == "Read Committed   is the default\nisolation level"
    assert eval_format.find_verbatim("short", text) is None and eval_format.find_verbatim("not in the text at all here", text) is None


def test_quote_step_failure_falls_back_and_costs_are_added():
    res = plain_result("Read Committed is the default [1].")
    base = eval_format.to_eval_record("q", Q, "plain", res)
    broken = eval_format.to_eval_record("q", Q, "plain", res, llm=ScriptedLLM("not json"))
    assert broken["claims"] == base["claims"]
    assert broken["cost"]["llm_calls"] == base["cost"]["llm_calls"] + 1
    assert broken["cost"]["total_tokens"] == base["cost"]["total_tokens"] + 110


def test_both_chunk_uses_the_question_system():
    se = chunk("se-both", "both", "Savepoint and isolation discussion in both engines.", source_type="stackexchange", version=None)
    res = {"answer": "Savepoints exist [1].", "sources": [{**se, "n": 1}], "usage": {"prompt_tokens": 1, "completion_tokens": 1},
           "timings": {"retrieval_s": 0, "llm_s": 1.0}}
    assert eval_format.to_eval_record("q", "sq q", "plain", res, question_system="sqlite")["claims"][0]["citations"][0]["system"] == "sqlite"
    assert eval_format.to_eval_record("q", "pg q", "plain", res, question_system="postgresql")["claims"][0]["citations"][0]["system"] == "postgresql"


def test_conflicts_map_to_harness_format_with_conflict_check():
    out = verifier.verified_answer(Q, BM25Retriever(CHUNKS), ScriptedLLM("Read Committed [1].", GOOD, CONFLICT_JSON), k=3, llm_conflicts=True)
    rec = eval_format.to_eval_record("q", Q, "verify", out)
    assert len(rec["conflicts"]) == 1
    cf = rec["conflicts"][0]
    assert cf["note"] == "PostgreSQL docs vs a Stack Exchange answer" and cf["side_a"] and cf["side_b"]
    for cit in cf["side_a"] + cf["side_b"]:
        assert CHUNK_TEXT[cit["chunk_id"]][cit["start"]:cit["end"]] == cit["excerpt"]
    flagged = [c for c in rec["claims"] if any(k["check"] == "conflict" and not k["passed"] for k in c["checks"])]
    assert flagged and all(any(k["check"] == "conflict" for k in c["checks"]) for c in rec["claims"])


CONFLICT_JSON = json.dumps({"conflicts": [{"summary_a": "Read Committed is the default", "sources_a": [1],
                                            "summary_b": "Serializable is the default", "sources_b": [2],
                                            "note": "PostgreSQL docs vs a Stack Exchange answer"}]})
