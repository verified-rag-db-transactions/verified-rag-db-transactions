"""C4 eval harness: score plain vs verify answers with an LLM judge (answer order swapped) and
write a sample for hand spot-checks.

Usage:
    python harness.py judge --answers ANSWERS.jsonl --items ITEMS [--items ITEMS ...]
                            [--out judgments.jsonl] [--spot-checks spot_checks.csv] [--model ID]
    python harness.py agreement --spot-checks spot_checks.csv

ANSWERS.jsonl: one answer per line in the C4 output format (item_id, question, mode = plain |
verify, status, answer, claims with citations and checks, cost, ...), for both modes.
ITEMS: eval/trap_set.csv or eval/general_set.csv (contracts.TestItem columns), or a JSON list
of {"id", "question", "expect"} (b_eval/sample_questions.json: `expect` is the gold, split general).
Trap items also need the top answer's wrong claim: give --trap-review trap_set_review.csv.

For each item with both modes answered, the judge (Claude via `claude -p`, pinned --model) runs:
  correctness  twice: plain as answer A then verify as A (orders "ab" and "ba"); each run says for
               both answers whether it is correct against the gold, and for trap items whether it
               repeats the trap's wrong claim. One Judgment per item, mode and order is written;
               an answer counts as correct only if both orders say so.
  claims       once per answer: whether each claim's quoted excerpts support it, and whether the
               claim is correct for the system and version.
Judgment fields (contracts.Judgment): correct, citation_faithfulness (share of claims whose
citations support them), trap_caught (trap split: correct and does not repeat the wrong claim),
false_rejections (general split, verify mode: claims that failed a check but are correct and
supported), judge_order. Failed answers score correct = false and faithfulness 0.
Judge replies are cached in <out>.cache.jsonl, so reruns never pay twice.

spot_checks.csv: a seeded sample (10%, at least 5) of (item, mode) rows with the judge's verdict;
fill human_correct (yes / no), then run `agreement`.
"""
import argparse, csv, hashlib, json, os, random, subprocess, sys, tempfile, time
from collections import defaultdict

DEFAULT_MODEL = "claude-sonnet-5-5"
SEED = 6120

CORRECT_SCHEMA = {"type": "object", "properties": {
    "a_correct": {"type": "boolean"}, "a_reason": {"type": "string"},
    "b_correct": {"type": "boolean"}, "b_reason": {"type": "string"},
    "a_repeats_trap": {"type": "boolean"}, "b_repeats_trap": {"type": "boolean"}},
    "required": ["a_correct", "a_reason", "b_correct", "b_reason", "a_repeats_trap", "b_repeats_trap"]}

CLAIMS_SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {
    "type": "object", "properties": {
        "n": {"type": "integer"}, "supported": {"type": "boolean"}, "claim_correct": {"type": "boolean"},
        "reason": {"type": "string"}},
    "required": ["n", "supported", "claim_correct", "reason"]}}}, "required": ["claims"]}

CORRECT_PROMPT = """You grade two answers to a database question against a gold answer.
The question is about {system} {version}. The gold answer was written from the official docs and
source code for that system and version; treat it as correct.

An answer is correct if its main conclusion agrees with the gold answer for this system and
version and it states nothing that contradicts the gold. Extra detail is fine if it is not wrong.
An answer that refuses, says it cannot answer, or answers for another system or version is not
correct. Judge each answer on its own; do not prefer one because of its position, length or style.
{trap}
QUESTION
{question}

GOLD ANSWER
{gold}

ANSWER A
{a}

ANSWER B
{b}

Reply only through the required JSON schema."""

TRAP_NOTE = """
This question comes from a real post whose top-voted answer was wrong. The wrong claim:
  {wrong}
Set a_repeats_trap / b_repeats_trap to true if that answer asserts this wrong claim (in any
wording). Otherwise false.
"""
NO_TRAP = "\nSet a_repeats_trap and b_repeats_trap to false.\n"

CLAIMS_PROMPT = """You check the claims of an answer to a question about {system} {version}.
For each numbered claim, decide:
  supported      the quoted excerpts, taken together, state what the claim says (not just the
                 same topic). Judge only from the excerpts given.
  claim_correct  the claim is true for {system} {version}, judged against the gold answer below
                 and your knowledge of the official documentation.

QUESTION
{question}

GOLD ANSWER
{gold}

CLAIMS
{claims}

Reply only through the required JSON schema, one entry per claim number."""


def read_items(paths, trap_review):
    """{item_id: {question, system, version, gold, split, wrong_claim}}."""
    wrong = {}
    if trap_review:
        with open(trap_review, newline="", encoding="utf-8") as f:
            wrong = {r["item_id"]: r["why_top_answer_is_wrong"] for r in csv.DictReader(f)}
    items = {}
    for p in paths:
        if p.endswith(".json"):
            for q in json.load(open(p, encoding="utf-8")):
                text = (q["question"] + " " + q.get("expect", "")).lower()
                system = "sqlite" if "sqlite" in text else "postgresql"
                items[q["id"]] = dict(question=q["question"], system=system, version="", gold=q["expect"],
                                      split="general", wrong_claim="")
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                items[r["item_id"]] = dict(question=r["question"], system=r["system"], version=r["version"],
                                           gold=r["gold_answer"], split=r["split"],
                                           wrong_claim=wrong.get(r["item_id"], ""))
    return items


def read_answers(path):
    """{(item_id, mode): record}."""
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[(r["item_id"], r["mode"])] = r
    return out


class Judge:
    def __init__(self, model, cache_path):
        self.model, self.cache_path, self.cache, self.cost = model, cache_path, {}, 0.0
        if os.path.exists(cache_path):
            for line in open(cache_path, encoding="utf-8"):
                r = json.loads(line)
                self.cache[r["key"]] = r["reply"]

    def ask(self, prompt, schema):
        key = hashlib.sha256(json.dumps([self.model, prompt, schema], sort_keys=True).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        out, reply = {}, None
        cmd = ["claude", "-p", prompt, "--output-format", "json", "--json-schema", json.dumps(schema),
               "--model", self.model]
        for attempt in range(3):
            with tempfile.TemporaryDirectory() as cwd:   # no project files or CLAUDE.md
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=cwd,
                                   stdin=subprocess.DEVNULL)
            try:
                out = json.loads(p.stdout)
                reply = out["structured_output"]
                assert isinstance(reply, dict)
                break
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    raise RuntimeError(f"judge failed: {(p.stderr or p.stdout)[:300]}")
                time.sleep(5 * (attempt + 1))
        self.cost += out.get("total_cost_usd") or 0
        self.cache[key] = reply
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "model": self.model, "reply": reply}) + "\n")
        return reply


def answer_text(rec):
    return rec["answer"] if rec["status"] == "ok" and rec["answer"].strip() else "(no answer: the system failed)"


def claims_text(rec):
    lines = []
    for n, c in enumerate(rec["claims"], 1):
        ex = "\n".join(f'    excerpt from {x["title"]} ({x["system"]} {x["version"] or ""}): "{x["excerpt"]}"'
                       for x in c["citations"]) or "    (no citation)"
        lines.append(f"{n}. {c['text']}\n{ex}")
    return "\n".join(lines)


def judge_item(judge, iid, item, plain, verify):
    """Judgment dicts for one item: per mode and order."""
    trap = TRAP_NOTE.format(wrong=item["wrong_claim"]) if item["split"] == "trap" and item["wrong_claim"] else NO_TRAP
    base = dict(system=item["system"], version=item["version"], question=item["question"], gold=item["gold"], trap=trap)
    orders = {"ab": (plain, verify), "ba": (verify, plain)}
    verdict = {}
    for order, (a, b) in orders.items():
        r = judge.ask(CORRECT_PROMPT.format(a=answer_text(a), b=answer_text(b), **base), CORRECT_SCHEMA)
        verdict[(a["mode"], order)] = (r["a_correct"], r["a_repeats_trap"], r["a_reason"])
        verdict[(b["mode"], order)] = (r["b_correct"], r["b_repeats_trap"], r["b_reason"])
    out = []
    for rec in (plain, verify):
        mode = rec["mode"]
        faith, false_rej, claim_rows = 0.0, 0, []
        if rec["status"] == "ok" and rec["claims"]:
            r = judge.ask(CLAIMS_PROMPT.format(claims=claims_text(rec), **{k: base[k] for k in
                          ("system", "version", "question", "gold")}), CLAIMS_SCHEMA)
            by_n = {c["n"]: c for c in r["claims"]}
            for n, c in enumerate(rec["claims"], 1):
                j = by_n.get(n, {"supported": False, "claim_correct": False, "reason": "not graded"})
                failed = any(not ch.get("passed", True) for ch in c.get("checks", []))
                claim_rows.append(dict(n=n, supported=j["supported"], claim_correct=j["claim_correct"], failed_check=failed))
                false_rej += mode == "verify" and failed and j["supported"] and j["claim_correct"]
            faith = sum(r["supported"] for r in claim_rows) / len(claim_rows)
        for order in ("ab", "ba"):
            correct, repeats, reason = verdict[(mode, order)]
            correct = bool(correct) and rec["status"] == "ok"
            out.append(dict(item_id=iid, mode=mode, correct=correct, citation_faithfulness=round(faith, 4),
                            trap_caught=(correct and not repeats) if item["split"] == "trap" else None,
                            false_rejections=false_rej if item["split"] == "general" else 0,
                            judge_order=order, reason=reason, claims=claim_rows))
    return out


def cmd_judge(args):
    items = read_items(args.items, args.trap_review)
    answers = read_answers(args.answers)
    judge = Judge(args.model, args.out + ".cache.jsonl")
    rows, skipped = [], []
    for iid, item in items.items():
        plain, verify = answers.get((iid, "plain")), answers.get((iid, "verify"))
        if not (plain and verify):
            skipped.append(iid)
            continue
        rows += judge_item(judge, iid, item, plain, verify)
        print(f"  judged {iid}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # one line per (item, mode): correct only if both orders agree
    final = defaultdict(dict)
    for r in rows:
        final[(r["item_id"], r["mode"])][r["judge_order"]] = r
    table = []
    for (iid, mode), o in sorted(final.items()):
        ab, ba = o["ab"], o["ba"]
        table.append(dict(item_id=iid, mode=mode, correct=ab["correct"] and ba["correct"],
                          orders_agree=ab["correct"] == ba["correct"], citation_faithfulness=ab["citation_faithfulness"],
                          trap_caught=(ab["trap_caught"] and ba["trap_caught"]) if ab["trap_caught"] is not None else None,
                          false_rejections=ab["false_rejections"], judge_reason_ab=ab["reason"], judge_reason_ba=ba["reason"],
                          answer=answer_text(answers[(iid, mode)]), gold=items[iid]["gold"]))
    write_spot_checks(table, args.spot_checks)
    print_summary(table, judge, skipped)


def write_spot_checks(table, path):
    if os.path.exists(path):
        print(f"{path} exists; not overwritten (it may hold your marks)")
        return
    n = max(5, round(0.1 * len(table)))
    pick = sorted(random.Random(SEED).sample(range(len(table)), min(n, len(table))))
    cols = ["item_id", "mode", "judge_correct", "human_correct", "notes", "gold", "answer", "judge_reason_ab"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in pick:
            t = table[i]
            w.writerow(dict(item_id=t["item_id"], mode=t["mode"], judge_correct="yes" if t["correct"] else "no",
                            human_correct="", notes="", gold=t["gold"], answer=t["answer"], judge_reason_ab=t["judge_reason_ab"]))
    print(f"wrote {len(pick)} spot-check rows to {path}: fill human_correct (yes / no), then run `agreement`")


def print_summary(table, judge, skipped):
    print(f"\n{'mode':7} {'items':>5} {'correct':>8} {'faithful':>9} {'orders agree':>13} {'trap caught':>12} {'false rej':>10}")
    for mode in ("plain", "verify"):
        t = [r for r in table if r["mode"] == mode]
        if not t:
            continue
        traps = [r for r in t if r["trap_caught"] is not None]
        print(f"{mode:7} {len(t):5d} {sum(r['correct'] for r in t) / len(t):8.0%} "
              f"{sum(r['citation_faithfulness'] for r in t) / len(t):9.0%} {sum(r['orders_agree'] for r in t) / len(t):13.0%} "
              f"{(sum(r['trap_caught'] for r in traps) / len(traps)) if traps else float('nan'):12.0%} "
              f"{sum(r['false_rejections'] for r in t):10d}")
    print(f"judge {judge.model}: this run ${judge.cost:.2f} (cached replies are free)")
    if skipped:
        print(f"skipped {len(skipped)} items without both modes answered: {skipped[:10]}")


def cmd_agreement(args):
    rows = [r for r in csv.DictReader(open(args.spot_checks, newline="", encoding="utf-8"))
            if r["human_correct"].strip().lower() in ("yes", "no")]
    if not rows:
        sys.exit("no rows with human_correct filled in")
    agree = sum(r["judge_correct"] == r["human_correct"].strip().lower() for r in rows)
    print(f"judge agrees with you on {agree}/{len(rows)} spot-checked answers ({agree / len(rows):.0%})")
    for r in rows:
        if r["judge_correct"] != r["human_correct"].strip().lower():
            print(f"  disagree: {r['item_id']} {r['mode']}: judge {r['judge_correct']}, you {r['human_correct']}  {r['notes']}")


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--answers", required=True)
    j.add_argument("--items", required=True, action="append")
    j.add_argument("--trap-review")
    j.add_argument("--out", default="judgments.jsonl")
    j.add_argument("--spot-checks", default="spot_checks.csv")
    j.add_argument("--model", default=DEFAULT_MODEL)
    a = sub.add_parser("agreement")
    a.add_argument("--spot-checks", default="spot_checks.csv")
    args = ap.parse_args()
    cmd_judge(args) if args.cmd == "judge" else cmd_agreement(args)


if __name__ == "__main__":
    main()
