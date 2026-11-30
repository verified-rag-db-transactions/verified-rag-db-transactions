"""Offline tests for the verified loop with a scripted LLM (no endpoint or index needed)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier  # noqa: E402
from llm import LLMResult  # noqa: E402
from retrieval import BM25Retriever  # noqa: E402
from test_app import CHUNKS  # noqa: E402

GOOD = json.dumps({"claims": [{"claim": "c", "cites": [1], "supported": True, "system_match": True,
                               "engine_not_driver": True, "reason": "ok"}]})
BAD = json.dumps({"claims": [{"claim": "c", "cites": [1], "supported": False, "system_match": True,
                              "engine_not_driver": True, "reason": "not in source"}]})


class ScriptedLLM:
    """Returns the queued replies in order and records every prompt."""
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, max_tokens=512, temperature=0.0):
        self.calls.append(messages)
        return LLMResult(self.replies.pop(0), prompt_tokens=100, completion_tokens=10, latency_s=1.0)


def run(llm, q="What is the default isolation level in PostgreSQL?", **kw):
    return verifier.verified_answer(q, BM25Retriever(CHUNKS), llm, k=3, **kw)


def test_detect_system_and_version():
    assert verifier.detect_system("Does SQLite roll back the whole transaction?") == "sqlite"
    assert verifier.detect_system("psycopg2 autocommit in Postgres") == "postgresql"
    assert verifier.detect_system("Compare SQLite and PostgreSQL locking") is None
    assert verifier.detect_system("What is a savepoint?") is None
    assert verifier.detect_version("Behavior in PostgreSQL 15?") == "15"
    assert verifier.detect_version("PostgreSQL 9") is None


def test_passes_first_time():
    out = run(ScriptedLLM("Read Committed [1].", GOOD))
    v = out["verification"]
    assert v["status"] == "passed" and v["retries"] == 0 and out["mode"] == "verified"
    assert [s["step"] for s in out["timings"]["steps"]] == ["retrieve", "draft", "check"]
    assert out["usage"] == {"prompt_tokens": 200, "completion_tokens": 20}
    assert out["timings"]["llm_s"] == 2.0 and "Not fully verified" not in out["answer"]


def test_failed_check_rewrites_query_and_retries():
    llm = ScriptedLLM("Wrong [1].", BAD, "write-ahead logging durable commits", "Commits are durable [1].", GOOD)
    out = run(llm)
    v = out["verification"]
    assert v["status"] == "passed" and v["retries"] == 1
    assert v["attempts"][1]["query"] == "write-ahead logging durable commits"
    assert "reviewer" not in llm.calls[3][1]["content"]  # critique never reaches the redraft


def test_gives_up_after_two_retries_and_flags_answer():
    llm = ScriptedLLM(*(["Wrong [1].", BAD, "q"] * 2 + ["Wrong [1].", BAD]))
    out = run(llm)
    assert out["verification"]["status"] == "failed_after_retries" and out["verification"]["retries"] == 2
    assert "Not fully verified" in out["answer"]


def test_detected_system_filters_retrieval():
    out = verifier.verified_answer("Is SQLite isolation serializable?", BM25Retriever(CHUNKS),
                                   ScriptedLLM("SQLite is serializable [1].", GOOD), k=5)
    assert out["verification"]["system"] == "sqlite"
    assert {s["system"] for s in out["sources"]} <= {"sqlite", "both"}


def test_precheck_flags_cross_system_and_missing_citation():
    srcs = [{"n": 1, "system": "postgresql", "version": "17"}, {"n": 2, "system": "sqlite", "version": "3.54.1"}]
    assert verifier.precheck("x [1]", srcs, "sqlite", None) == ["[1] is about postgresql but the question is about sqlite."]
    assert verifier.precheck("no cite", srcs, None, None) == ["The draft cites no source."]
    assert "does not exist" in verifier.precheck("x [1] [7]", srcs, None, None)[0]
    assert "PostgreSQL 17 but the question names PostgreSQL 15" in verifier.precheck("x [1]", srcs, "postgresql", "15")[0]


def test_unparseable_check_is_asked_again_then_reported_as_unchecked():
    out = run(ScriptedLLM("Read Committed [1].", "I think it is fine.", "still not json"))
    assert out["verification"]["status"] == "unchecked" and not out["verification"]["attempts"][0]["check_ok"]
    assert [s["step"] for s in out["timings"]["steps"]] == ["retrieve", "draft", "check", "check_retry"]
    assert "Not verified" in out["answer"]


def test_malformed_check_recovers_on_second_try():
    out = run(ScriptedLLM("Read Committed [1].", "oops", GOOD))
    assert out["verification"]["status"] == "passed"


def test_stops_when_rewrite_returns_same_sources():
    out = run(ScriptedLLM("Wrong [1].", BAD, "default isolation level in PostgreSQL"), q="default isolation level")
    v = out["verification"]
    assert v["stopped_same_sources"] and v["status"] == "failed_after_retries" and v["retries"] == 0
    assert "Not fully verified" in out["answer"]


def test_budget_stops_retries():
    ticks = iter(range(0, 1000, 50))  # each clock() call advances 50 s
    out = run(ScriptedLLM("Wrong [1].", BAD), budget_s=60, clock=lambda: next(ticks))
    assert out["verification"]["budget_exhausted"] and out["verification"]["retries"] == 0
    assert "Not fully verified" in out["answer"]
