"""Offline tests for the pipeline, citations and the query log (no LLM or index needed).

    python -m pytest app/
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import log_summary  # noqa: E402
import pipeline  # noqa: E402
import render  # noqa: E402
import telemetry  # noqa: E402
from llm import LLMResult  # noqa: E402
import retrieval  # noqa: E402
from retrieval import BM25Retriever  # noqa: E402


def chunk(cid, system, text, source_type="doc", version="17", title="T", **kw):
    base = {k: None for k in ("section", "symbols", "author", "author_url", "license", "tag")}
    return {**base, "chunk_id": cid, "source_type": source_type, "system": system, "version": version,
            "title": title, "url": f"https://example.org/{cid}", "text": text, **kw}


CHUNKS = [
    chunk("pg-iso", "postgresql", "Read Committed is the default isolation level in PostgreSQL."),
    chunk("sq-iso", "sqlite", "SQLite transactions are serializable.", version="3.54.1"),
    chunk("se-both", "both", "Savepoint and isolation discussion.", source_type="stackexchange", version=None),
    chunk("pg-wal", "postgresql", "Write-ahead logging makes commits durable."),
]


class FakeLLM:
    def __init__(self, text):
        self.text, self.messages = text, None

    def chat(self, messages, max_tokens=512, temperature=0.0):
        self.messages = messages
        return LLMResult(self.text, prompt_tokens=100, completion_tokens=20, latency_s=1.5)


def test_retriever_ranks_and_filters_by_system():
    r = BM25Retriever(CHUNKS)
    assert r.search("default isolation level", k=1)[0]["chunk_id"] == "pg-iso"
    sqlite_hits = [c["chunk_id"] for c in r.search("serializable isolation", k=5, system="sqlite")]
    assert "pg-iso" not in sqlite_hits and "sq-iso" in sqlite_hits and "se-both" in sqlite_hits


def test_retriever_returns_nothing_for_unrelated_query():
    assert BM25Retriever(CHUNKS).search("kubernetes", k=3) == []


def test_cited_numbers_handles_lists_duplicates_and_out_of_range():
    assert pipeline.cited_numbers("A [2]. B [1, 2]. C [9] [3]", n_sources=3) == [2, 1, 3]


def test_answer_returns_only_cited_sources_in_order():
    llm = FakeLLM("PostgreSQL defaults to Read Committed [1]. SQLite is serializable [2].")
    out = pipeline.answer("default isolation level", BM25Retriever(CHUNKS), llm, k=3)
    assert [c["n"] for c in out["citations"]] == [1, 2]
    assert out["usage"] == {"prompt_tokens": 100, "completion_tokens": 20}
    prompt = llm.messages[1]["content"]
    assert "[1] PostgreSQL 17 docs" in prompt and "Question: default isolation level" in prompt


def test_logged_answer_writes_one_record(tmp_path):
    log = tmp_path / "q.jsonl"
    llm = FakeLLM("Read Committed [1].")
    out = telemetry.logged_answer(lambda q, **kw: pipeline.answer(q, BM25Retriever(CHUNKS), llm, **kw),
                                  "default isolation", k=2, path=log)
    rec = json.loads(log.read_text())
    assert rec["total_tokens"] == 120 and rec["gpu_s"] == 1.5 and rec["n_cited"] == 1
    assert rec["cited_chunk_ids"] == ["pg-iso"] and not rec["cold_start_suspected"]
    assert rec["est_cost_usd"] == pytest.approx(1.5 * 1.42 / 3600, abs=1e-6)
    assert out["log"]["query_id"] == rec["query_id"]


def test_logged_answer_logs_errors_and_reraises(tmp_path):
    log = tmp_path / "q.jsonl"

    def boom(q, **kw):
        raise TimeoutError("cold start")

    with pytest.raises(TimeoutError):
        telemetry.logged_answer(boom, "q", path=log)
    rec = json.loads(log.read_text())
    assert rec["error"] == "TimeoutError: cold start" and rec["gpu_s"] is None


def test_summary_skips_errors_and_cold_starts_in_latency():
    rows = [telemetry.make_record("q", {"usage": {"prompt_tokens": 10, "completion_tokens": 5},
                                        "timings": {"retrieval_s": 0.01, "llm_s": s}}, total_s=s + 0.1)
            for s in (1.0, 2.0, 120.0)]
    rows.append(telemetry.make_record("q", total_s=1.0, error="boom"))
    s = log_summary.summarize(rows)
    assert (s["queries"], s["errors"], s["cold_starts"]) == (4, 1, 1)
    assert s["llm_s_p95"] == 2.0 and s["gpu_s_total"] == pytest.approx(123.0)


def test_retrieval_score_does_not_overwrite_stack_exchange_score():
    c = chunk("se-x", "postgresql", "isolation level answer", source_type="stackexchange", score=7)
    hit = BM25Retriever([c, *CHUNKS]).search("isolation answer", k=1)[0]
    assert hit["score"] == 7 and "retrieval_score" in hit


ANSWER_WITH_CODE = (
    "Use arrays carefully [1]. Inline `a[1]` is code.\n"
    "```sql\nSELECT arr[2] FROM t; -- [3]\n```\n"
    "Also see [2], [12]."
)


def test_citations_inside_code_are_ignored():
    assert pipeline.cited_numbers(ANSWER_WITH_CODE, n_sources=3) == [1, 2]
    assert pipeline.invalid_numbers(ANSWER_WITH_CODE, n_sources=3) == [12]
    assert [m.group(0) for m in pipeline.find_citations(ANSWER_WITH_CODE)] == ["[1]", "[2]", "[12]"]


def test_unterminated_fence_masks_to_the_end():
    assert pipeline.cited_numbers("See [1].\n```\nx[2]", n_sources=3) == [1]


def test_answer_reports_invalid_citations_and_log_keeps_them(tmp_path):
    llm = FakeLLM("Read Committed [1] [7].")
    out = telemetry.logged_answer(lambda q, **kw: pipeline.answer(q, BM25Retriever(CHUNKS), llm, **kw),
                                  "default isolation", k=2, path=tmp_path / "q.jsonl")
    assert out["invalid_citations"] == [7] and out["log"]["invalid_citations"] == [7]


def test_linkify_leaves_code_alone_and_flags_invalid():
    sources = [{**c, "n": i} for i, c in enumerate(CHUNKS[:3], 1)]
    md = render.linkify(ANSWER_WITH_CODE, sources)
    assert "`a[1]`" in md and "SELECT arr[2] FROM t; -- [3]" in md
    assert "[\\[1\\]](https://example.org/pg-iso" in md and "[\\[2\\]](https://example.org/sq-iso" in md
    assert ":red[~~\\[12\\]~~]" in md


def test_dollars_escaped_outside_code_only():
    assert render.escape_dollars("costs $1 and `$2` then $3") == "costs \\$1 and `$2` then \\$3"


@pytest.mark.parametrize("title,lang", [
    ("src/backend/access/transam/xact.c", "c"), ("src/include/access/xact.h", "c"),
    ("test/savepoint.test", "tcl"), ("README", "text"), ("src/test/README.md", "text"),
])
def test_code_language_from_extension(title, lang):
    assert render.code_language({"title": title}) == lang


def test_bm25_text_is_the_hybrid_retrievers():
    # One tokenizer and one passage text for the app's BM25 and the A5 index (corpus/hybrid_retriever.py),
    # so the two BM25 rankings cannot drift apart.
    import hybrid_retriever
    import retrieval
    assert retrieval.tokenize is hybrid_retriever.tokenize
    assert retrieval.index_text is hybrid_retriever.passage_text
    c = chunk("pg-x", "postgresql", "VACUUM cannot run inside a transaction block.", section="Notes",
              symbols=["ExecVacuum"])
    assert retrieval.tokenize(retrieval.index_text(c)) == ["t", "notes", "execvacuum", "vacuum", "cannot",
                                                           "run", "inside", "a", "transaction", "block"]


def test_bm25_version_filter_drops_other_pg_versions_only():
    chunks = [chunk("pg13", "postgresql", "isolation level default", version="13"),
              chunk("pg17", "postgresql", "isolation level default", version="17"),
              chunk("se", "postgresql", "isolation level answer", source_type="stackexchange", version=None),
              chunk("sq", "sqlite", "isolation level sqlite", version="3.54.1")]
    ids = [c["chunk_id"] for c in BM25Retriever(chunks).search("isolation level", k=10, version="13")]
    assert sorted(ids) == ["pg13", "se", "sq"]


def test_answer_passes_version_and_log_records_it(tmp_path):
    seen = {}

    class Spy(BM25Retriever):
        def search(self, query, k=6, system=None, version=None):
            seen["version"] = version
            return super().search(query, k=k, system=system, version=version)

    log = tmp_path / "q.jsonl"
    telemetry.logged_answer(lambda q, **kw: pipeline.answer(q, Spy(CHUNKS), FakeLLM("x [1]"), **kw),
                            "default isolation", system="postgresql", version="17", path=log)
    assert seen["version"] == "17" and json.loads(log.read_text())["version_filter"] == "17"


def test_logged_answer_without_version_does_not_pass_it(tmp_path):
    # An answer_fn without a version argument (e.g. an older pipeline) still works.
    def fn(q, system=None, k=6):
        return pipeline.answer(q, BM25Retriever(CHUNKS), FakeLLM("x [1]"), system=system, k=k)
    telemetry.logged_answer(fn, "default isolation", path=tmp_path / "q.jsonl")


@pytest.mark.parametrize("llm_s, completion_tokens, cold", [
    (31.5, 512, False),   # a long warm answer (measured: 512 tokens in 31.5 s)
    (58.0, 512, False),   # the same answer during a burst of 16 requests
    (25.0, 10, False),
    (180.0, 512, True),   # waited ~2.5 min for the GPU to start
    (160.0, 20, True),
])
def test_cold_start_allows_for_decoding_time(llm_s, completion_tokens, cold):
    assert telemetry.cold_start_suspected(llm_s, completion_tokens) is cold


def test_query_log_stdout(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("QUERY_LOG_STDOUT", "1")
    telemetry.write({"query_id": "abc"}, tmp_path / "q.jsonl")
    assert capsys.readouterr().out == 'query_log {"query_id": "abc"}\n'


def test_load_retriever_falls_back_to_bm25_without_index(tmp_path):
    path = tmp_path / "chunks" / "chunks.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(c) + "\n" for c in CHUNKS))
    r, name = retrieval.load_retriever(path)
    assert name == "bm25" and isinstance(r, BM25Retriever)


def test_verification_summary_levels():
    assert render.verification_summary({"status": "passed", "retries": 0}) == (
        "success", "Verified: every cited claim passed the checks.")
    assert render.verification_summary({"status": "passed", "retries": 1})[1].endswith("after 1 retry.")
    assert render.verification_summary({"status": "unchecked"})[0] == "warning"
    level, msg = render.verification_summary({"status": "failed_after_retries", "retries": 2, "budget_exhausted": True})
    assert level == "warning" and "after 2 retries" in msg and "time budget" in msg


def test_claim_rows_marks_each_check():
    rows = render.claim_rows([{"claim": "x", "cites": [1, 2], "supported": True, "system_match": False,
                               "reason": "other db"}, "junk"])
    assert rows == [{"claim": "x", "cites": "[1], [2]", "supported": "✅", "system_match": "❌",
                     "engine_not_driver": "?", "reason": "other db"}]


def test_log_records_verification_fields():
    result = {"usage": {"prompt_tokens": 10, "completion_tokens": 5},
              "timings": {"retrieval_s": 0.1, "llm_s": 20.0, "steps": [{"step": "retrieve"}, {"step": "draft"},
                                                                       {"step": "check"}]},
              "verification": {"status": "passed", "retries": 0}}
    rec = telemetry.make_record("q", result, mode="verified")
    assert (rec["verification_status"], rec["retries"], rec["llm_calls"]) == ("passed", 0, 2)
    plain = telemetry.make_record("q", {"usage": {"prompt_tokens": 1, "completion_tokens": 1},
                                        "timings": {"retrieval_s": 0.1, "llm_s": 2.0}})
    assert (plain["verification_status"], plain["llm_calls"]) == (None, 1)
