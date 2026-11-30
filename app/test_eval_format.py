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
    return verifier.verified_answer(Q, BM25Retriever(CHUNKS), ScriptedLLM(*replies), k=3)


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
