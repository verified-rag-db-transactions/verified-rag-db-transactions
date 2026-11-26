# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Check data/raw/stackexchange/answers.jsonl and print counts."""
import collections
import json
import pathlib

OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" / "stackexchange"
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
print("OK")
