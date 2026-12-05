# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A8: draw a stratified random subset of the trap set and write a blind labeling sheet.

The sheet keeps the id and what the second labeler needs to judge the item, and drops
every label column, so the second labeler never sees the first labeler's answers.

Usage:
  python eval/a8_make_sheet.py TRAP_SET.csv --per-type 6 --seed 6120
  (defaults match the eval set columns: item_id, trap_type; shown: question, system, version,
  gold_answer, source_post; change them with --id-col, --type-col, --label-cols, --show-cols)
Writes eval/a8_sheet.csv (to fill in) and eval/a8_sample_ids.csv (the drawn ids, for the record).
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trap_set", type=Path)
    ap.add_argument("--per-type", type=int, default=6, help="items drawn from each type")
    ap.add_argument("--seed", type=int, default=6120)
    ap.add_argument("--id-col", default="item_id")
    ap.add_argument("--type-col", default="trap_type", help="column to stratify by")
    ap.add_argument("--label-cols", default="trap_type",
                    help="comma-separated columns the second labeler fills in blind")
    ap.add_argument("--show-cols", default="question,system,version,gold_answer,source_post",
                    help="comma-separated columns shown to the second labeler")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    label_cols = [c for c in args.label_cols.split(",") if c]
    show_cols = [c for c in args.show_cols.split(",") if c]
    with open(args.trap_set, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows, "empty trap set"
    missing = {args.id_col, args.type_col, *label_cols, *show_cols} - set(rows[0])
    assert not missing, f"columns not in the trap set: {sorted(missing)}"
    leaked = set(show_cols) & set(label_cols)
    assert not leaked, f"a label column would be shown to the second labeler: {sorted(leaked)}"
    ids = [r[args.id_col] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids in the trap set"

    by_type = defaultdict(list)
    for r in rows:
        by_type[r[args.type_col]].append(r)
    rng = random.Random(args.seed)
    drawn = []
    for t in sorted(by_type):
        group = sorted(by_type[t], key=lambda r: r[args.id_col])
        k = min(args.per_type, len(group))
        drawn += rng.sample(group, k)
        print(f"type {t!r}: {len(group)} items, drew {k}")
    rng.shuffle(drawn)  # mix types so the sheet order does not reveal them

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sheet = args.out_dir / "a8_sheet.csv"
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([args.id_col, *show_cols, *label_cols, "notes"])
        for r in drawn:
            w.writerow([r[args.id_col], *(r[c] for c in show_cols), *([""] * len(label_cols)), ""])
    with open(args.out_dir / "a8_sample_ids.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([args.id_col, "seed", "per_type"])
        for r in drawn:
            w.writerow([r[args.id_col], args.seed, args.per_type])
    print(f"wrote {len(drawn)} items to {sheet}; fill in: {', '.join(label_cols)}")


if __name__ == "__main__":
    main()
