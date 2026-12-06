# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Check data/raw/stackexchange/answers.jsonl and corpus/stackexchange_ids.csv, print counts."""
import collections
import csv
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "stackexchange"
# answers.jsonl is part of the frozen snapshot (commit 4098cdd): an edited answer must fail here
ANSWERS_SHA256 = "572ee31698a46eb018e7d4a840283ee8fdbc91d919ead6a1abe900d795b8fcf6"
_got = hashlib.sha256((OUT / "answers.jsonl").read_bytes()).hexdigest()
assert _got == ANSWERS_SHA256, f"answers.jsonl differs from the frozen snapshot: sha256 {_got[:12]} != {ANSWERS_SHA256[:12]}"
rows = [json.loads(line) for line in open(OUT / "answers.jsonl", encoding="utf-8")]
assert rows, "no rows"

keys = [(r["site"], r["answer_id"]) for r in rows]
assert len(keys) == len(set(keys)), "duplicate answer_id within a site"
for r in rows:
    for k in ("answer_url", "author_name", "license", "system", "question_id", "body_html"):
        assert r.get(k), (k, r["site"], r["answer_id"])
    assert r["score"] >= 1, r["answer_id"]
    assert r["answer_url"].endswith(f"/a/{r['answer_id']}"), r["answer_url"]
    assert r["system"] in ("postgresql", "sqlite", "both"), r["system"]
    assert r["systems"] and (r["system"] == "both") == (len(r["systems"]) == 2), r["answer_id"]
    assert r["tag_pairs"], r["answer_id"]
assert len(rows) <= 6000, "over the 6,000 cap"

print("total", len(rows))
for field in ("site", "system", "license"):
    print(field, dict(collections.Counter(r[field] for r in rows)))
print("site+system", dict(collections.Counter((r["site"], r["system"]) for r in rows)))
print("answers per tag pair (an answer counts in each pair its question has):")
for k, n in sorted(collections.Counter((r["site"], p) for r in rows for p in r["tag_pairs"]).items()):
    print("  ", k, n)
print("tagged with both systems:", sum(r["system"] == "both" for r in rows))

# the curated list of answers to index must be a subset of the collected answers
with open(ROOT / "corpus" / "stackexchange_ids.csv", newline="", encoding="utf-8") as f:
    ids = list(csv.DictReader(f))
by_key = {(r["site"], r["answer_id"]): r for r in rows}
picked = {(r["site"], int(r["answer_id"])) for r in ids}
assert len(picked) == len(ids), "duplicate answer in stackexchange_ids.csv"
for r in ids:
    a = by_key.get((r["site"], int(r["answer_id"])))
    assert a and a["question_id"] == int(r["question_id"]) and a["system"] == r["system"], r["answer_id"]
print("to index (stackexchange_ids.csv):", len(ids), "answers from",
      len({(r["site"], r["question_id"]) for r in ids}), "questions,",
      dict(collections.Counter(r["system"] for r in ids)))

# answers held out for the trap set: collected, and kept out of the list with their whole question
with open(ROOT / "corpus" / "stackexchange_holdout_ids.csv", newline="", encoding="utf-8") as f:
    held = list(csv.DictReader(f))
held_keys = {(r["site"], int(r["answer_id"])) for r in held}
assert len(held_keys) == len(held), "duplicate answer in stackexchange_holdout_ids.csv"
for r in held:
    a = by_key.get((r["site"], int(r["answer_id"])))
    assert a and a["question_id"] == int(r["question_id"]) and a["system"] == r["system"], r["answer_id"]
assert not held_keys & picked, ("held-out answer in the list", sorted(held_keys & picked))
held_q = {(r["site"], int(r["question_id"])) for r in held}
picked_q = {(r["site"], int(r["question_id"])) for r in ids}
assert not held_q & picked_q, ("held-out question in the list", sorted(held_q & picked_q))
# near-duplicates of held-out questions that role C asked to remove (not trap posts themselves)
NEAR_DUP_Q = {("stackoverflow", 13531115)}  # shares a long quote with held-out question 2775595 (answer 2776934)
assert not NEAR_DUP_Q & picked_q, ("near-duplicate of a held-out question in the list", sorted(NEAR_DUP_Q & picked_q))
print("held out (stackexchange_holdout_ids.csv):", len(held), "answers from", len(held_q),
      "questions, none in the list")
print("OK")
