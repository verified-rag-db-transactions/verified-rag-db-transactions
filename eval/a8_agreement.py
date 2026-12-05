# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A8: inter-annotator agreement between the trap set's labels and a second labeler's blind labels.

For each label column it reports the number of items, raw agreement, Cohen's kappa with a
95% bootstrap confidence interval, and the confusion matrix (rows: first labeler, columns:
second labeler). Items the second labeler left blank are skipped and counted.

Usage:
  python eval/a8_agreement.py TRAP_SET.csv eval/a8_sheet.csv (defaults: --id-col item_id --label-cols trap_type)
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_ci(a, b, reps=2000, seed=6120):
    rng = random.Random(seed)
    n = len(a)
    stats = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([a[i] for i in idx], [b[i] for i in idx])
        if k == k:  # skip nan
            stats.append(k)
    stats.sort()
    if not stats:
        return float("nan"), float("nan")
    return stats[int(0.025 * len(stats))], stats[min(len(stats) - 1, int(0.975 * len(stats)))]


def norm(v):
    return " ".join(v.strip().lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trap_set", type=Path)
    ap.add_argument("sheet", type=Path)
    ap.add_argument("--id-col", default="item_id")
    ap.add_argument("--label-cols", default="trap_type")
    args = ap.parse_args()
    label_cols = [c for c in args.label_cols.split(",") if c]

    with open(args.trap_set, newline="", encoding="utf-8") as f:
        first = {r[args.id_col]: r for r in csv.DictReader(f)}
    with open(args.sheet, newline="", encoding="utf-8") as f:
        second = list(csv.DictReader(f))
    unknown = [r[args.id_col] for r in second if r[args.id_col] not in first]
    assert not unknown, f"sheet ids not in the trap set: {unknown[:5]}"

    for col in label_cols:
        pairs = [(norm(first[r[args.id_col]][col]), norm(r[col])) for r in second]
        blank = sum(1 for _, y in pairs if not y)
        pairs = [(x, y) for x, y in pairs if y]
        a, b = [x for x, _ in pairs], [y for _, y in pairs]
        n = len(pairs)
        agree = sum(x == y for x, y in pairs)
        k = cohen_kappa(a, b)
        lo, hi = bootstrap_ci(a, b) if n else (float("nan"), float("nan"))
        print(f"== {col}: n={n} (blank {blank}), raw agreement {agree}/{n}"
              f" = {agree / n:.3f}" if n else f"== {col}: no labeled items (blank {blank})")
        if not n:
            continue
        print(f"   Cohen's kappa {k:.3f}, 95% bootstrap CI [{lo:.3f}, {hi:.3f}]")
        labels = sorted(set(a) | set(b))
        width = max(len(s) for s in labels + ["first \\ second"])
        col = max(len(s) for s in labels)
        print("   " + "first \\ second".ljust(width) + "  " + "  ".join(s.rjust(col) for s in labels))
        cm = Counter(pairs)
        for x in labels:
            print("   " + x.ljust(width) + "  " + "  ".join(str(cm[(x, y)]).rjust(col) for y in labels))


if __name__ == "__main__":
    main()
