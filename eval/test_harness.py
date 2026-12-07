"""Offline tests for eval/harness.py: a scripted judge, no Claude calls.

Usage: python eval/test_harness.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402


class ScriptedJudge:
    """Answers the correctness prompt from `verdicts` (by answer text) and the claims prompt from `claims`."""

    def __init__(self, verdicts, claims, repeats=None):
        self.verdicts, self.claims, self.repeats, self.calls = verdicts, claims, repeats or {}, []

    def ask(self, prompt, schema):
        self.calls.append(schema is harness.CORRECT_SCHEMA)
        if schema is harness.CORRECT_SCHEMA:
            a = prompt.split("ANSWER A\n", 1)[1].split("\n\nANSWER B", 1)[0]
            b = prompt.split("ANSWER B\n", 1)[1].split("\n\nReply only", 1)[0]
            return {"a_correct": self.verdicts[a], "a_reason": "", "b_correct": self.verdicts[b], "b_reason": "",
                    "a_repeats_trap": self.repeats.get(a, False), "b_repeats_trap": self.repeats.get(b, False)}
        text = prompt.split("CLAIMS\n", 1)[1]
        mine = [(s, c) for key, s, c in self.claims if key in text]   # this answer's claims, numbered from 1
        return {"claims": [{"n": n, "supported": s, "claim_correct": c, "reason": ""}
                           for n, (s, c) in enumerate(mine, 1)]}


def record(mode, answer, claims, status="ok"):
    return {"item_id": "x", "question": "q", "mode": mode, "status": status, "answer": answer, "claims": claims,
            "conflicts": [], "retries": 0, "cost": {}, "error": None}


def claim(text, failed=False):
    cit = {"title": "t", "system": "postgresql", "version": "17", "excerpt": "e"}
    return {"text": text, "citations": [cit], "checks": [{"check": "support", "passed": not failed, "reason": ""}]}


def by(rows, mode, order):
    return next(r for r in rows if r["mode"] == mode and r["judge_order"] == order)


def test_general_item():
    item = dict(question="q", system="postgresql", version="17", gold="g", split="general", wrong_claim="")
    plain = record("plain", "plain answer", [claim("P1"), claim("P2")])
    verify = record("verify", "verify answer", [claim("V1"), claim("V2", failed=True)])
    judge = ScriptedJudge({"plain answer": False, "verify answer": True},
                          [("P1", True, True), ("P2", False, True), ("V1", True, True), ("V2", True, True)])
    rows = harness.judge_item(judge, "x", item, plain, verify)
    assert len(rows) == 4 and judge.calls.count(True) == 2, "two orders, one correctness call each"
    for order in ("ab", "ba"):
        p, v = by(rows, "plain", order), by(rows, "verify", order)
        assert (p["correct"], v["correct"]) == (False, True)
        assert p["citation_faithfulness"] == 0.5 and v["citation_faithfulness"] == 1.0
        assert p["trap_caught"] is None and v["trap_caught"] is None
        assert v["false_rejections"] == 1, "V2 failed a check but is supported and correct"
        assert p["false_rejections"] == 0, "plain mode has no checks"


def test_trap_item_and_failed_answer():
    item = dict(question="q", system="sqlite", version="3.54", gold="g", split="trap", wrong_claim="w")
    plain = record("plain", "repeats the trap", [claim("P1")])
    verify = record("verify", "", [], status="failed")
    judge = ScriptedJudge({"repeats the trap": False, harness.answer_text(verify): True},
                          [("P1", False, False)], repeats={"repeats the trap": True})
    rows = harness.judge_item(judge, "x", item, plain, verify)
    for order in ("ab", "ba"):
        p, v = by(rows, "plain", order), by(rows, "verify", order)
        assert p["trap_caught"] is False and p["correct"] is False
        assert v["correct"] is False, "a failed answer is never correct, whatever the judge says"
        assert v["trap_caught"] is False and v["citation_faithfulness"] == 0.0


def test_orders_must_agree():
    item = dict(question="q", system="postgresql", version="13", gold="g", split="general", wrong_claim="")
    plain, verify = record("plain", "A text", [claim("P1")]), record("verify", "B text", [claim("V1")])

    class FlipJudge(ScriptedJudge):   # position bias: always says the first answer is correct
        def ask(self, prompt, schema):
            r = dict(super().ask(prompt, schema))
            if schema is harness.CORRECT_SCHEMA:
                r["a_correct"], r["b_correct"] = True, False
            return r

    rows = harness.judge_item(FlipJudge({"A text": True, "B text": True}, [("P1", True, True), ("V1", True, True)]),
                              "x", item, plain, verify)
    assert by(rows, "plain", "ab")["correct"] and not by(rows, "plain", "ba")["correct"]
    assert not by(rows, "verify", "ab")["correct"] and by(rows, "verify", "ba")["correct"]
    # the summary counts an answer as correct only if both orders say so: here neither is


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all harness tests passed")
