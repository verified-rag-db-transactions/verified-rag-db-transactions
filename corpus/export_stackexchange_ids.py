"""Export the Stack Exchange answer and question ids from data/raw/stackexchange/answers.jsonl
and zip them for sharing. No answer bodies are included, only ids, URLs and titles.

    python corpus/export_stackexchange_ids.py

Writes data/export/stackexchange_ids.zip with:
  questions.csv  one row per (site, question_id), the key to exclude from eval sets
  answers.csv    one row per answer in the corpus
  README.txt     what the files are
"""
import collections
import csv
import io
import json
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw" / "stackexchange" / "answers.jsonl"
OUT = ROOT / "data" / "export" / "stackexchange_ids.zip"
DOMAIN = {"dba": "dba.stackexchange.com", "stackoverflow": "stackoverflow.com"}

rows = [json.loads(line) for line in open(SRC, encoding="utf-8")]
assert rows, "no rows in answers.jsonl"
rows.sort(key=lambda r: (r["site"], r["question_id"], r["answer_id"]))


def to_csv(header, records):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(records)
    return buf.getvalue().encode("utf-8-sig")  # BOM so Excel opens it as UTF-8


answers = to_csv(
    ["site", "question_id", "answer_id", "answer_url", "system", "score", "is_accepted"],
    [[r["site"], r["question_id"], r["answer_id"], r["answer_url"], r["system"], r["score"], r["is_accepted"]]
     for r in rows])

questions = {}
counts = collections.Counter()
for r in rows:
    key = (r["site"], r["question_id"])
    counts[key] += 1
    questions.setdefault(key, r)
questions_csv = to_csv(
    ["site", "question_id", "question_url", "question_title", "system", "answers_in_corpus"],
    [[s, q, f"https://{DOMAIN[s]}/q/{q}", r["question_title"], r["system"], counts[(s, q)]]
     for (s, q), r in questions.items()])

by_site = collections.Counter(r["site"] for r in rows)
q_by_site = collections.Counter(s for s, _ in questions)
readme = f"""Stack Exchange ids in the transactions RAG corpus (tasks A1-A3)

answers.csv    {len(rows)} answers ({', '.join(f'{s} {n}' for s, n in sorted(by_site.items()))})
questions.csv  {len(questions)} questions ({', '.join(f'{s} {n}' for s, n in sorted(q_by_site.items()))})

To keep eval questions out of the index, match on (site, question_id).
question_id is numbered per site, so the same number on dba and stackoverflow is a different question.
Answers are CC BY-SA (see each answer_url); this export has no answer text.
"""

OUT.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("stackexchange_ids/answers.csv", answers)
    z.writestr("stackexchange_ids/questions.csv", questions_csv)
    z.writestr("stackexchange_ids/README.txt", readme)

print(f"wrote {OUT} ({len(rows)} answers, {len(questions)} questions)")
