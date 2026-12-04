"""Tests for eval/metrics.py on synthetic judgments (no judge calls).

Usage: python eval/test_metrics.py
"""
import csv, json, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def judgment(iid, mode, order, correct, faith=1.0, trap=None, false_rej=0):
    return {"item_id": iid, "mode": mode, "judge_order": order, "correct": correct, "citation_faithfulness": faith,
            "trap_caught": trap, "false_rejections": false_rej}


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def both(iid, mode, **kw):
    ab = dict(kw)
    ba = dict(kw, correct=kw.get("correct_ba", kw["correct"]), trap=kw.get("trap_ba", kw.get("trap")))
    for d in (ab, ba):
        d.pop("correct_ba", None)
        d.pop("trap_ba", None)
    return [judgment(iid, mode, "ab", **ab), judgment(iid, mode, "ba", **ba)]


def test_orders_and_subsets():
    with tempfile.TemporaryDirectory() as d:
        j = os.path.join(d, "j.jsonl")
        write(j, both("g1", "plain", correct=True, faith=0.5) + both("g1", "verify", correct=True, faith=1.0, false_rej=2)
              + both("g2", "plain", correct=True, correct_ba=False) + both("g2", "verify", correct=True)
              + both("t1", "plain", correct=False, trap=False) + both("t1", "verify", correct=True, trap=True)
              + both("t2", "plain", correct=True, trap=True) + both("t2", "verify", correct=True, trap=True, trap_ba=False))
        _, per = metrics.load_run(f"full={j}")
        assert per[("g2", "plain")]["correct"] is False, "correct needs both orders"
        assert per[("t2", "verify")]["trap"] is False, "trap caught needs both orders"
        rows = [per[(i, "verify")] for i in ("g1", "g2", "t1", "t2")]
        assert metrics.metric(metrics.subset(rows, "trap"), "trap") == 0.5
        assert metrics.metric(metrics.subset(rows, "general"), "false_rej") == 1.0, "false rejections: general items only"
        assert metrics.metric([per[(i, "plain")] for i in ("g1", "g2", "t1", "t2")], "correct") == 0.5


def test_paired_ci():
    a = {str(i): {"x": 0.0} for i in range(20)}
    same = metrics.paired_ci(a, a, "x", 2000, 1)
    assert same[:3] == (0.0, 0.0, 0.0) and same[3] == 20, "identical modes: zero difference, zero-width CI"
    b = {str(i): {"x": 1.0 if i < 10 else 0.0} for i in range(20)}
    d, lo, hi, n = metrics.paired_ci(a, b, "x", 2000, 1)
    assert d == 0.5 and lo < 0.5 < hi and 0.0 <= lo and hi <= 1.0, (d, lo, hi)
    assert metrics.paired_ci(a, b, "x", 2000, 1) == (d, lo, hi, n), "same seed, same CI"


def test_cli_with_ablation_and_breakdown():
    with tempfile.TemporaryDirectory() as d:
        full, abl, ans = (os.path.join(d, n) for n in ("full.jsonl", "abl.jsonl", "ans.jsonl"))
        write(full, both("t1", "plain", correct=False, trap=False) + both("t1", "verify", correct=True, trap=True)
              + both("t2", "plain", correct=False, trap=False) + both("t2", "verify", correct=True, trap=True))
        write(abl, both("t1", "plain", correct=False, trap=False) + both("t1", "verify", correct=False, trap=False)
              + both("t2", "plain", correct=False, trap=False) + both("t2", "verify", correct=True, trap=True))
        write(ans, [{"item_id": i, "mode": m, "cost": {"total_tokens": 100 if m == "plain" else 300, "latency_s": 1,
                                                      "gpu_seconds": 1, "llm_calls": 1 if m == "plain" else 3}}
                    for i in ("t1", "t2") for m in ("plain", "verify")])
        ts, tr = os.path.join(d, "trap_set.csv"), os.path.join(d, "trap_review.csv")
        with open(ts, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["item_id", "trap_type"]); w.writerows([["t1", "wrong_system"], ["t2", "outdated"]])
        with open(tr, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["item_id", "corrected"]); w.writerows([["t1", "yes"], ["t2", "no"]])
        out = os.path.join(d, "r.md")
        subprocess.run([sys.executable, os.path.join(HERE, "metrics.py"), "--run", f"full={full}:{ans}",
                        "--run", f"no-check={abl}", "--trap-set", ts, "--trap-review", tr, "--out", out,
                        "--csv", os.path.join(d, "r.csv"), "--resamples", "500"], check=True, capture_output=True)
        md = open(out).read()
        assert "| Trap catch rate | 0.0% | 100.0% | 50.0% | 100.0% [" in md, md
        assert "no-check: verify - full: verify" in md and "-50.0% [" in md, md
        assert "| Tokens / query | 100.00 | 300.00 |" in md, md
        assert "| wrong_system | 1 | 0.0% | 100.0% | 0.0% |" in md and "| corrected = yes | 1 |" in md, md


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all metrics tests passed")
