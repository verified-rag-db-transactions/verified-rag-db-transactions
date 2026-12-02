# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Write corpus/stackexchange_ids.csv: one row per collected answer.

That file is now the curated list of answers to index (role C removed answers about
other databases and eval questions), so this script will not overwrite it. Pass
--force only to start over from every collected answer.

Usage: python corpus/export_stackexchange_ids.py [--force]
"""
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw" / "stackexchange" / "answers.jsonl"
OUT = ROOT / "corpus" / "stackexchange_ids.csv"
COLS = ["site", "question_id", "answer_id", "question_url", "answer_url", "question_title",
        "system", "score", "is_accepted", "license"]

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT.name} is the curated list of answers to index; not overwriting it")

rows = [json.loads(line) for line in open(SRC, encoding="utf-8")]
rows.sort(key=lambda r: (r["site"], r["question_id"], r["answer_id"]))
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(COLS)
    for r in rows:
        domain = r["answer_url"].split("/")[2]
        w.writerow([r["site"], r["question_id"], r["answer_id"], f"https://{domain}/q/{r['question_id']}",
                    r["answer_url"], r["question_title"], r["system"], r["score"], r["is_accepted"], r["license"]])

questions = {(r["site"], r["question_id"]) for r in rows}
assert len(rows) == len({(r["site"], r["answer_id"]) for r in rows}), "duplicate answers"
print(f"wrote {len(rows)} answers from {len(questions)} questions to {OUT.name}")
