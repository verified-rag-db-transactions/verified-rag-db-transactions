"""Offline tests of eval/run_eval.py with a scripted model and retriever (no GPU, no index, no endpoint).

    python eval/test_run_eval.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_eval  # noqa: E402

ITEMS = ["--items", str(HERE / "general_set.csv")]
PG, LITE = "gen-dba-124424", "gen-dba-158219"  # a PostgreSQL 13 item and a SQLite item of the general set


class Res:
    def __init__(self, text):
        self.text, self.prompt_tokens, self.completion_tokens, self.latency_s = text, 100, 20, 0.01


class ScriptedLLM:
    def chat(self, messages, max_tokens=512, temperature=0.0):
        if "fact checker" in messages[0]["content"]:
            return Res(json.dumps({"claims": [{"claim": "SQLite undoes only the failed statement", "cites": [1],
                                               "supported": False, "system_match": True, "engine_not_driver": True,
                                               "reason": "r"}]}))
        return Res("SQLite undoes only the failed statement [1].")


class ScriptedRetriever:
    def __init__(self):
        self.calls = []

    def search(self, q, k=6, system=None, version=None):
        self.calls.append((system, version))
        return [{"chunk_id": "c1", "url": "u", "title": "t", "section": "s", "system": system or "sqlite",
                 "version": version, "source_type": "doc", "text": "SQLite undoes only the failed statement.", "path": "p"}]


def run(out, *extra, retriever=None):
    """run_eval.main with scripted parts; returns the SystemExit message, or "" if it finished."""
    run_eval.LLM = ScriptedLLM
    run_eval.load_retriever = lambda path: (retriever or ScriptedRetriever(), "hybrid")
    sys.argv = ["run_eval.py", *ITEMS, "--out", str(out), "--only", f"{PG},{LITE}", *extra]
    try:
        run_eval.main()
    except SystemExit as e:
        return str(e)
    return ""


def records(out):
    return [json.loads(line) for line in open(out)]


def test_versions_and_format(tmp):
    ret = ScriptedRetriever()
    assert run(tmp / "p.jsonl", "--mode", "plain", retriever=ret) == ""
    assert sorted(set(ret.calls)) == [("postgresql", "13"), ("sqlite", None)]  # SQLite gets no version
    for r in records(tmp / "p.jsonl"):
        assert r["mode"] == "plain" and r["status"] == "ok" and r["claims"]
        assert set(r["cost"]) == {"total_tokens", "latency_s", "gpu_seconds", "llm_calls"} and "quote_cost" in r
    meta = json.loads((tmp / "p.jsonl.meta.json").read_text())
    assert meta["mode"] == "plain" and meta["retriever"] == "hybrid" and meta["commit"]


def test_skip_check_is_dropped_from_records(tmp):
    assert run(tmp / "v.jsonl", "--mode", "verify", "--max-retries", "0", "--skip-check", "support") == ""
    checks = {c["check"] for r in records(tmp / "v.jsonl") for cl in r["claims"] for c in cl["checks"]}
    assert "support" not in checks and "system_version" in checks


def test_resume_guard_and_redo(tmp):
    out = tmp / "r.jsonl"
    assert run(out, "--mode", "plain") == ""
    assert run(out, "--mode", "plain", "--redo", PG, "--k", "10").startswith(f"{out} was started with other k")
    assert run(out, "--mode", "plain", "--redo", PG) == ""
    assert [r["item_id"] for r in records(out)].count(PG) == 2  # the redo appends; the last record wins
    assert json.loads(Path(str(out) + ".meta.json").read_text())["redone"][0]["items"] == [PG]
    assert run(out, "--mode", "plain", "--redo", "nope").startswith("--redo ids not in --items")


def test_resume_on_new_commit(tmp):
    out = tmp / "c.jsonl"
    assert run(out, "--mode", "plain") == ""
    meta_path = Path(str(out) + ".meta.json")
    meta = json.loads(meta_path.read_text())
    meta["commit"] = "0" * 40  # pretend the run started on another commit
    meta_path.write_text(json.dumps(meta))
    msg = run(out, "--mode", "plain", "--redo", PG)
    assert "started with other commit" in msg and "--resume-on-new-commit" in msg
    history = subprocess.run(["git", "rev-parse", "--verify", "-q", "04dd16b^"], cwd=HERE, capture_output=True, text=True)
    if history.returncode:  # shallow checkout (CI): no history to compare commits
        print("  (skip the commit comparison: no git history)")
        return
    old = history.stdout.strip()
    assert "app/verifier.py" in run_eval.answer_code_changes(old, "HEAD")  # #59 changed the verifier after it


def main():
    for test in (test_versions_and_format, test_skip_check_is_dropped_from_records, test_resume_guard_and_redo,
                 test_resume_on_new_commit):
        with tempfile.TemporaryDirectory() as d:
            test(Path(d))
        print(f"ok  {test.__name__}")
    print("all run_eval tests passed")


if __name__ == "__main__":
    main()
