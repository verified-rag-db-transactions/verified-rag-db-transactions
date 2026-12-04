"""C5 metrics: turn harness judgments into the results table, with paired bootstrap CIs.

Usage:
    python eval/metrics.py --run full=judgments.jsonl:answers.jsonl
                           [--run no-support=judgments_nosupport.jsonl:answers_nosupport.jsonl ...]
                           [--trap-set eval/trap_set.csv --trap-review trap_set_review.csv]
                           [--out results.md] [--csv results.csv] [--resamples 10000] [--seed 6120]

Each --run is NAME=JUDGMENTS[:ANSWERS]: a judgments file from `harness.py judge` (plain and
verify answers of the same items) and, optionally, the answers file it judged, for cost.
The first run is the main comparison; later runs (e.g. ablations, B6) are compared with it.

Per item and mode, an answer is correct only if both judge orders (ab, ba) say so, and a trap
is caught only if both orders say so. Metrics, per mode:
  correct                 share of answers judged correct
  citation_faithfulness   mean share of an answer's claims whose citations support them
  trap_catch              share of trap items caught (also per trap type and on the
                          corrected = yes subset when --trap-set / --trap-review are given)
  false_rejections        mean per general item (verify mode; 0 in plain mode)
  tokens, latency_s, gpu_seconds, llm_calls   mean cost per query (from the answers file)
Differences (verify - plain in each run; each later run's verify - the first run's verify) use a
paired bootstrap over items: items are resampled with replacement and both answers of an item
stay together. CIs are 95% percentile intervals.
"""
import argparse, csv, json, random, statistics, sys
from collections import defaultdict

COST = ("total_tokens", "latency_s", "gpu_seconds", "llm_calls")


def load_run(spec):
    name, _, paths = spec.partition("=")
    jpath, _, apath = paths.partition(":")
    if not name or not jpath:
        sys.exit(f"--run must be NAME=JUDGMENTS[:ANSWERS], got {spec!r}")
    orders = defaultdict(dict)
    for line in open(jpath, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            orders[(r["item_id"], r["mode"])][r["judge_order"]] = r
    per = {}
    for key, o in orders.items():
        if set(o) != {"ab", "ba"}:
            sys.exit(f"{jpath}: {key} is missing a judge order ({sorted(o)})")
        ab, ba = o["ab"], o["ba"]
        per[key] = dict(correct=ab["correct"] and ba["correct"], faith=ab["citation_faithfulness"],
                        trap=None if ab["trap_caught"] is None else (ab["trap_caught"] and ba["trap_caught"]),
                        false_rej=ab["false_rejections"], general=ab["trap_caught"] is None)
    if apath:
        for line in open(apath, encoding="utf-8"):
            if line.strip():
                a = json.loads(line)
                if (a["item_id"], a["mode"]) in per:
                    per[(a["item_id"], a["mode"])].update({k: a["cost"].get(k, 0) for k in COST})
    return name, per


def items(per, mode):
    return sorted(iid for iid, m in per if m == mode)


def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def metric(rows, key):
    """Mean of a per-answer metric over rows (dicts); None values are left out."""
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return mean(vals)


def paired_ci(a, b, key, resamples, seed):
    """Mean of b - a over items both have, with a 95% paired bootstrap CI. a, b: {item_id: row}."""
    ids = [i for i in sorted(set(a) & set(b)) if a[i].get(key) is not None and b[i].get(key) is not None]
    if not ids:
        return float("nan"), float("nan"), float("nan"), 0
    diffs = [float(b[i][key]) - float(a[i][key]) for i in ids]
    rng = random.Random(seed)
    boots = sorted(mean([diffs[rng.randrange(len(diffs))] for _ in diffs]) for _ in range(resamples))
    return mean(diffs), boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1], len(ids)


def fmt(x, pct):
    if x != x:   # nan
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.2f}"


METRICS = [("correct", "Correct", True, None), ("faith", "Citation faithfulness", True, None),
           ("trap", "Trap catch rate", True, "trap"), ("false_rej", "False rejections / general item", False, "general"),
           ("total_tokens", "Tokens / query", False, None), ("latency_s", "Latency (s) / query", False, None),
           ("gpu_seconds", "GPU-seconds / query", False, None), ("llm_calls", "LLM calls / query", False, None)]


def subset(rows, which):
    if which == "trap":
        return [r for r in rows if r["trap"] is not None]
    if which == "general":
        return [r for r in rows if r["general"]]
    return rows


def table(runs, resamples, seed):
    """Markdown lines and CSV rows for every metric, mode and comparison."""
    main_name, main = runs[0]
    md = ["| Metric | " + " | ".join(f"{n}: {m}" for n, _ in runs for m in ("plain", "verify") if n == main_name or m == "verify")
          + " | " + " | ".join([f"{main_name}: verify - plain"] + [f"{n}: verify - {main_name}: verify" for n, _ in runs[1:]]) + " |"]
    md.append("|" + "---|" * (md[0].count("|") - 1))
    out = []
    for key, label, pct, which in METRICS:
        cells, any_value = [], False
        for n, per in runs:
            for m in ("plain", "verify"):
                if n != main_name and m == "plain":
                    continue
                rows = subset([per[(i, m)] for i in items(per, m)], which)
                v = metric(rows, key)
                any_value |= v == v
                cells.append(fmt(v, pct))
                out.append(dict(metric=label, run=n, mode=m, value=v, n=len([r for r in rows if r.get(key) is not None])))
        if not any_value:
            continue
        diffs = []
        comparisons = [(f"{main_name}: verify - plain", main, "plain", main, "verify")]
        comparisons += [(f"{n}: verify - {main_name}: verify", main, "verify", per, "verify") for n, per in runs[1:]]
        for name, pa, ma, pb, mb in comparisons:
            a = {i: pa[(i, ma)] for i in items(pa, ma) if pa[(i, ma)] in subset([pa[(i, ma)]], which)}
            b = {i: pb[(i, mb)] for i in items(pb, mb) if pb[(i, mb)] in subset([pb[(i, mb)]], which)}
            d, lo, hi, n = paired_ci(a, b, key, resamples, seed)
            diffs.append("-" if d != d else f"{fmt(d, pct)} [{fmt(lo, pct)}, {fmt(hi, pct)}]")
            out.append(dict(metric=label, run=name, mode="diff", value=d, ci_low=lo, ci_high=hi, n=n))
        md.append(f"| {label} | " + " | ".join(cells) + " | " + " | ".join(diffs) + " |")
    return md, out


def trap_breakdown(runs, trap_set, trap_review):
    """Trap catch rate per trap type and on the corrected = yes subset, per run and mode."""
    if not trap_set:
        return []
    types = {r["item_id"]: r["trap_type"] for r in csv.DictReader(open(trap_set, encoding="utf-8"))}
    corrected = {}
    if trap_review:
        corrected = {r["item_id"]: r["corrected"] == "yes" for r in csv.DictReader(open(trap_review, encoding="utf-8"))}
    groups = sorted(set(types.values())) + (["corrected = yes"] if corrected else [])
    cols = [(n, m) for n, _ in runs for m in ("plain", "verify") if n == runs[0][0] or m == "verify"]
    md = ["", "| Trap catch rate by group | n | " + " | ".join(f"{n}: {m}" for n, m in cols) + " |",
          "|---|---|" + "---|" * len(cols)]
    for g in groups:
        ids = [i for i in types if (corrected.get(i) if g == "corrected = yes" else types[i] == g)]
        cells, count = [], 0
        for n, m in cols:
            per = dict(runs)[n]
            caught = [per[(i, m)]["trap"] for i in ids if (i, m) in per and per[(i, m)]["trap"] is not None]
            count = max(count, len(caught))
            cells.append(fmt(mean([float(c) for c in caught]), True))
        if count:
            md.append(f"| {g} | {count} | " + " | ".join(cells) + " |")
    return md if len(md) > 3 else []


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--trap-set")
    ap.add_argument("--trap-review")
    ap.add_argument("--out", default="results.md")
    ap.add_argument("--csv", default="results.csv")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=6120)
    args = ap.parse_args()
    runs = [load_run(s) for s in args.run]
    md, rows = table(runs, args.resamples, args.seed)
    md += trap_breakdown(runs, args.trap_set, args.trap_review)
    n_items = len(items(runs[0][1], "verify"))
    md = [f"Results: {n_items} items; 95% paired bootstrap CIs over items ({args.resamples} resamples, seed {args.seed}).", ""] + md
    text = "\n".join(md) + "\n"
    print(text)
    open(args.out, "w", encoding="utf-8").write(text)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "run", "mode", "value", "ci_low", "ci_high", "n"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} and {args.csv}")


if __name__ == "__main__":
    main()
