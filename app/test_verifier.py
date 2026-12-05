"""Offline tests for the verified loop with a scripted LLM (no endpoint or index needed)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier  # noqa: E402
from llm import LLMResult  # noqa: E402
from retrieval import BM25Retriever  # noqa: E402
from test_app import CHUNKS, chunk  # noqa: E402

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
    kw.setdefault("detect_conflicts", False)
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


class VersionSpy(BM25Retriever):
    seen = None

    def search(self, query, k=6, system=None, version=None):
        VersionSpy.seen = version
        return super().search(query, k=k, system=system)


class NoVersionRetriever(BM25Retriever):
    def search(self, query, k=6, system=None):
        return super().search(query, k=k, system=system)


def test_version_filters_retrieval_and_checks():
    def go(q, **kw):
        VersionSpy.seen = "unset"
        out = verifier.verified_answer(q, VersionSpy(CHUNKS), ScriptedLLM("Read Committed [1].", GOOD), k=3,
                                       detect_conflicts=False, max_retries=0, **kw)
        return out, VersionSpy.seen

    out, seen = go("What is the default isolation level in PostgreSQL?", version="13")
    assert seen == "13" and out["verification"]["version"] == "13"
    assert go("What is the default isolation level in PostgreSQL 15?")[1] == "15"  # named in the question
    assert go("What is the default isolation level in PostgreSQL 15?", version="17")[1] == "17"  # explicit wins
    assert go("Is SQLite isolation serializable?", version="13")[1] is None  # no PostgreSQL version for SQLite
    assert go("What is the default isolation level?")[1] is None


def test_retriever_without_version_argument_still_works():
    out = verifier.verified_answer("What is the default isolation level in PostgreSQL 15?", NoVersionRetriever(CHUNKS),
                                   ScriptedLLM("Read Committed [1].", GOOD), k=3, detect_conflicts=False, max_retries=0)
    assert out["verification"]["attempts"][0]["query"]


def test_detected_system_filters_retrieval():
    out = verifier.verified_answer("Is SQLite isolation serializable?", BM25Retriever(CHUNKS),
                                   ScriptedLLM("SQLite is serializable [1].", GOOD), k=5, detect_conflicts=False)
    assert out["verification"]["system"] == "sqlite"
    assert {s["system"] for s in out["sources"]} <= {"sqlite", "both"}


def test_precheck_flags_cross_system_and_missing_citation():
    srcs = [{"n": 1, "system": "postgresql", "version": "17"}, {"n": 2, "system": "sqlite", "version": "3.54.1"}]
    assert verifier.precheck("x [1]", srcs, "sqlite", None) == ["[1] is about postgresql but the question is about sqlite."]
    assert verifier.precheck("no cite", srcs, None, None) == ["The draft cites no source."]
    assert "does not exist" in verifier.precheck("x [1] [7]", srcs, None, None)[0]
    assert "PostgreSQL 17 but the question names PostgreSQL 15" in verifier.precheck("x [1]", srcs, "postgresql", "15")[0]


def test_precheck_ignores_brackets_inside_code():
    srcs = [{"n": 1, "system": "postgresql", "version": "17"}]
    assert verifier.precheck("Use `a[7]` or\n```\nSELECT arr[9];\n```\nfor arrays [1].", srcs, None, None) == []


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


CONFLICT = json.dumps({"conflicts": [{"summary_a": "Read Committed is the default", "sources_a": [1],
                                       "summary_b": "Serializable is the default", "sources_b": [2],
                                       "note": "PostgreSQL docs vs a Stack Exchange answer"}]})


def run_conflicts(*replies, **kw):
    kw.setdefault("llm_conflicts", True)
    return verifier.verified_answer("What is the default isolation level in PostgreSQL?", BM25Retriever(CHUNKS),
                                    ScriptedLLM(*replies), k=3, **kw)


def test_conflict_is_shown_with_both_sides_cited():
    out = run_conflicts("Read Committed [1].", GOOD, CONFLICT)
    assert out["verification"]["conflict_check"] == "ran" and len(out["conflicts"]) == 1
    assert "Sources disagree:" in out["answer"]
    assert "Side A: Read Committed is the default [1]." in out["answer"] and "Side B: Serializable is the default [2]." in out["answer"]
    assert {c["n"] for c in out["citations"]} == {1, 2}
    assert [s["step"] for s in out["timings"]["steps"]][-1] == "conflict"


def test_no_conflict_leaves_answer_unchanged():
    out = run_conflicts("Read Committed [1].", GOOD, json.dumps({"conflicts": []}))
    assert out["conflicts"] == [] and "Sources disagree" not in out["answer"]
    assert out["verification"]["conflict_check"] == "ran"


def test_invalid_conflicts_are_dropped():
    bad = json.dumps({"conflicts": [
        {"summary_a": "x", "sources_a": [1], "summary_b": "y", "sources_b": [1], "note": "same source on both sides"},
        {"summary_a": "x", "sources_a": [9], "summary_b": "y", "sources_b": [2], "note": "source does not exist"},
        {"summary_a": "", "sources_a": [1], "summary_b": "y", "sources_b": [2], "note": "empty summary"}]})
    out = run_conflicts("Read Committed [1].", GOOD, bad)
    assert out["conflicts"] == [] and out["verification"]["conflict_check"] == "ran"


def test_unusable_conflict_json_is_reported_not_fatal():
    out = run_conflicts("Read Committed [1].", GOOD, "no idea")
    assert out["verification"]["conflict_check"] == "bad_json" and out["conflicts"] == []


def test_conflict_step_is_skipped_when_budget_is_gone():
    ticks = iter(range(0, 1000, 40))
    out = run_conflicts("Read Committed [1].", GOOD, budget_s=60, clock=lambda: next(ticks))
    assert out["verification"]["conflict_check"] == "skipped_budget"


LOCK13 = chunk("lock13", "postgresql", "LOCK TABLE ACCESS SHARE MODE requires SELECT privileges on the target table. All other forms of LOCK require UPDATE privileges.", version="13", url="https://www.postgresql.org/docs/13/sql-lock.html#priv")
LOCK17 = chunk("lock17", "postgresql", "To lock a table the user must have the right privilege for the lockmode. MAINTAIN privileges permit any lockmode on the table.", version="17", url="https://www.postgresql.org/docs/17/sql-lock.html#priv")
LOCK15 = chunk("lock15", "postgresql", LOCK13["text"], version="15", url="https://www.postgresql.org/docs/15/sql-lock.html#priv")


def srcs(*cs):
    return [{**c, "n": i} for i, c in enumerate(cs, 1)]


def test_version_conflict_found_without_llm():
    out = verifier.version_conflicts("What privileges does LOCK TABLE need in PostgreSQL?", srcs(LOCK17, LOCK13, LOCK15))
    assert len(out) == 1
    c = out[0]
    assert c["note"] == "PostgreSQL 13 docs vs 17 docs" and c["sources_a"] == [2, 3] and c["sources_b"] == [1]
    assert "SELECT privileges" in c["summary_a"] and "MAINTAIN" in c["summary_b"]


def test_version_conflict_ignores_unrelated_changes_and_named_versions():
    assert verifier.version_conflicts("What is the default isolation level in PostgreSQL?", srcs(LOCK17, LOCK13)) == []
    assert verifier.version_conflicts("What privileges does LOCK TABLE need in PostgreSQL 17?", srcs(LOCK17, LOCK13), version="17") == []
    assert verifier.version_conflicts("lock table privileges", srcs(LOCK13, LOCK15)) == []  # identical text in both versions


def test_version_conflict_added_in_later_version():
    new = chunk("m17", "postgresql", "MERGE allows INSERT UPDATE and DELETE subcommands concurrently updated rows are reevaluated.", version="17", url="https://www.postgresql.org/docs/17/iso.html#x")
    old = chunk("m13", "postgresql", "Read Committed is the default isolation level.", version="13", url="https://www.postgresql.org/docs/13/iso.html#x")
    out = verifier.version_conflicts("How does MERGE handle concurrently updated rows?", srcs(old, new))
    assert out and out[0]["summary_a"] == "the PostgreSQL 13 docs do not say this" and "MERGE" in out[0]["summary_b"]


def test_llm_conflict_step_is_off_by_default():
    out = verifier.verified_answer("What is the default isolation level in PostgreSQL?", BM25Retriever(CHUNKS),
                                   ScriptedLLM("Read Committed [1].", GOOD), k=3)
    assert out["verification"]["conflict_check"] == "ran" and "conflict" not in [s["step"] for s in out["timings"]["steps"]]


def test_summary_cuts_at_sentence_boundaries_and_keeps_case():
    assert verifier._summary(["First sentence here.", "Second one."]) == "First sentence here; Second one"
    long = verifier._summary(["word " * 200])
    assert len(long) <= 454 and long.endswith("...") and not long.endswith("wor ...")
    assert verifier._summary(["A" * 20 + ".", "B" * 400 + "."], limit=300) == "A" * 20


def test_skip_checks_ignores_that_field_only():
    wrong_system = json.dumps({"claims": [{"claim": "c", "cites": [1], "supported": True, "system_match": False,
                                           "engine_not_driver": True, "reason": "other db"}]})
    out = run(ScriptedLLM("Read Committed [1].", wrong_system), max_retries=0)
    assert out["verification"]["status"] == "failed_after_retries"
    out = run(ScriptedLLM("Read Committed [1].", wrong_system), max_retries=0, skip_checks=("system_version",))
    assert out["verification"]["status"] == "passed"
    out = run(ScriptedLLM("Read Committed [1].", wrong_system), max_retries=0, skip_checks=("support",))
    assert out["verification"]["status"] == "failed_after_retries"  # system_match still counts


def test_skip_system_version_also_skips_the_rule_check():
    srcs = [{"n": 1, "system": "sqlite", "version": "3.54.1"}]
    assert verifier.precheck("x [1]", srcs, "postgresql", None)
    assert verifier.precheck("x [1]", srcs, "postgresql", None, skip_checks=("system_version",)) == []
    assert verifier.precheck("no cite", srcs, None, None, skip_checks=("system_version",))  # citation rules stay


def test_unknown_check_name_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        run(ScriptedLLM(), skip_checks=("nope",))


def test_plain_budget_packs_passages_within_budget():
    import plain_budget
    from test_app import CHUNKS
    srcs = [{**c, "n": i} for i, c in enumerate(CHUNKS, 1)]
    q = "What is the default isolation level?"
    one = plain_budget.pack(srcs, 10, q)
    assert len(one) == 1  # never fewer than one source
    everything = plain_budget.pack(srcs, 10**6, q)
    assert len(everything) == len(srcs)
    mid = plain_budget.pack(srcs, 400, q)
    chars = sum(len(m["content"]) for m in plain_budget.pipeline.build_messages(q, mid))
    assert len(mid) >= 1 and (len(mid) == 1 or chars / plain_budget.CHARS_PER_TOKEN <= 400 - plain_budget.COMPLETION_RESERVE)


def test_plain_budget_answer_has_pipeline_shape():
    import plain_budget
    out = plain_budget.budget_answer("What is the default isolation level in PostgreSQL?", BM25Retriever(CHUNKS),
                                     ScriptedLLM("Read Committed [1]."), token_budget=100000)
    assert out["mode"] == "plain_budget" and out["budget"]["passages"] == len(out["sources"])
    assert out["usage"] == {"prompt_tokens": 100, "completion_tokens": 10} and out["citations"]
