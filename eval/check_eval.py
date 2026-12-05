"""Checks that keep the frozen eval sets valid and out of the index.

Usage:
    python eval/check_eval.py [--index-ids IDS.csv]

Run from the repo root. Each check prints PASS, FAIL or SKIP (with the reason); a check
skips when its inputs are not on this branch, so it runs in full once the corpus (#39),
the trap-set freeze (#45) and the general set (#46) are merged. Exits 1 if any check fails.

  hashes     every file listed in a freeze table (eval/FREEZE.md, eval/GENERAL_SET.md) that
             is committed matches its SHA-256 and item count
  holdout    no question in eval/eval_holdout_ids.csv is in corpus/stackexchange_ids.csv
  citations  every gold citation in eval/*_set.csv points to a docs page or source file in
             data/raw at the item's version and pinned release, and its #anchor exists
  index      no held-out question is in the built index: --index-ids (site, question_id),
             or data/chunks/chunks.jsonl when present
  coverage   every eval item's question is in eval/eval_holdout_ids.csv
  overlap    no question is in both eval/trap_set.csv and eval/general_set.csv
  format     each eval set has exactly the TestItem columns, unique item_ids matching their
             source post, a valid system / version / split / trap_type, and a gold answer
             with citations
  tuning     no tuning question (b_eval/sample_questions.json, corpus/sample_queries.txt)
             shares a run of 5 words with an eval question's title
"""
import argparse, csv, hashlib, json, os, re, sys

ROOT = os.getcwd()
EVAL = os.path.join(ROOT, "eval")
RAW = os.path.join(ROOT, "data", "raw")
HOLDOUT = os.path.join(EVAL, "eval_holdout_ids.csv")
CORPUS = os.path.join(ROOT, "corpus", "stackexchange_ids.csv")
MANIFEST = os.path.join(ROOT, "corpus", "code_manifest.csv")
FREEZE_DOCS = ["FREEZE.md", "GENERAL_SET.md"]
SETS = ["trap_set.csv", "general_set.csv"]
COLUMNS = ["item_id", "question", "system", "version", "gold_answer", "gold_citations", "split",
           "trap_type", "source_post"]   # contracts.TestItem, in order
TRAP_TYPES = {"wrong_system", "outdated", "conflicting", "docs_vs_code", "driver_vs_engine", "wrong_semantics"}
VERSIONS = {"postgresql": {"13", "15", "17"}, "sqlite": {"3.54"}}
TUNING = [("b_eval/sample_questions.json", "json"), ("corpus/sample_queries.txt", "tsv")]
NGRAM = 5


def rel(p):
    return os.path.relpath(p, ROOT)


def ids(path, site="site", qid="question_id"):
    with open(path, newline="", encoding="utf-8") as f:
        return {(r[site], str(r[qid])) for r in csv.DictReader(f)}


def items(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_hashes():
    """(status, message) for each frozen file named in a freeze table."""
    rows = []
    for doc in FREEZE_DOCS:
        p = os.path.join(EVAL, doc)
        if not os.path.exists(p):
            continue
        for name, count, digest in re.findall(r"^\|\s*([\w.-]+\.csv)\s*\|\s*(\d+)\s*\|\s*([0-9a-f]{64})\s*\|",
                                              open(p, encoding="utf-8").read(), re.M):
            f = os.path.join(EVAL, name)
            if not os.path.exists(f):
                rows.append(("SKIP", f"{name}: listed in {doc} but not committed yet"))
                continue
            got = hashlib.sha256(open(f, "rb").read()).hexdigest()
            n = len(items(f))
            if got != digest:
                rows.append(("FAIL", f"{name}: SHA-256 {got[:12]}… != {digest[:12]}… in {doc}"))
            elif n != int(count):
                rows.append(("FAIL", f"{name}: {n} items != {count} in {doc}"))
            else:
                rows.append(("PASS", f"{name}: hash and {n} items match {doc}"))
    return rows or [("SKIP", "no freeze table (eval/FREEZE.md, eval/GENERAL_SET.md) on this branch")]


def check_holdout():
    missing = [rel(p) for p in (HOLDOUT, CORPUS) if not os.path.exists(p)]
    if missing:
        return [("SKIP", f"needs {', '.join(missing)}")]
    leaked = ids(HOLDOUT) & ids(CORPUS)
    if leaked:
        shown = ", ".join(f"{s}:{q}" for s, q in sorted(leaked)[:10])
        return [("FAIL", f"{len(leaked)} held-out questions in {rel(CORPUS)}: {shown}")]
    return [("PASS", f"none of {len(ids(HOLDOUT))} held-out questions is in {rel(CORPUS)}")]


def pinned_tags():
    """{(system, version): release tag} from corpus/code_manifest.csv, if present."""
    if not os.path.exists(MANIFEST):
        return {}
    return {(r["system"], r["version"]): r["tag"] for r in items(MANIFEST)}


def local_path(url):
    """(system, version, release tag or None, path under data/raw), or None if unknown."""
    url = url.split("#")[0]
    if m := re.match(r"https://www\.postgresql\.org/docs/(\d+)/(.+)", url):
        return "postgresql", m[1], None, f"docs/postgresql/{m[1]}/{m[2]}"
    if m := re.match(r"https://github\.com/postgres/postgres/blob/(REL_(\d+)_\w+)/(.+)", url):
        return "postgresql", m[2], m[1], f"code/postgresql/{m[2]}/{m[3]}"
    if m := re.match(r"https://(?:www\.)?sqlite\.org/(?:docs/)?([\w/.-]+\.html)", url):
        for d in ("3.54.1", "all"):
            if os.path.exists(os.path.join(RAW, "docs", "sqlite", d, m[1])):
                return "sqlite", "3.54", None, f"docs/sqlite/{d}/{m[1]}"
        return "sqlite", "3.54", None, f"docs/sqlite/3.54.1/{m[1]}"
    if m := re.match(r"https://github\.com/sqlite/sqlite/blob/(version-(3\.\d+)\.\d+)/(.+)", url):
        return "sqlite", m[2], m[1], f"code/sqlite/{m[1][len('version-'):]}/{m[3]}"
    return None


def citation_problem(url, version, tags):
    lp = local_path(url)
    if lp is None:
        return "not a PostgreSQL/SQLite docs or pinned source URL"
    system, ver, tag, path = lp
    full = os.path.join(RAW, path)
    if not os.path.exists(full):
        return f"not in data/raw: {path}"
    if ver.split(".")[0] != str(version).split(".")[0]:
        return f"version {ver} != item version {version}"
    if tag and tags:
        want = next((t for (s, v), t in tags.items() if s == system and v.split(".")[0] == ver.split(".")[0]), None)
        if want and tag != want:
            return f"pinned to {tag}, corpus pins {want}"
    if "#" in url:
        anchor = url.split("#", 1)[1]
        page = open(full, encoding="utf-8", errors="replace").read()
        if not re.search(rf'(id|name)="{re.escape(anchor)}"', page, re.I):
            return f"anchor #{anchor} not in {path}"
    return None


def check_citations():
    present = [s for s in SETS if os.path.exists(os.path.join(EVAL, s))]
    if not present:
        return [("SKIP", "no eval set (eval/trap_set.csv, eval/general_set.csv) on this branch")]
    if not os.path.isdir(RAW):
        return [("SKIP", f"needs data/raw for {', '.join(present)}")]
    tags, rows = pinned_tags(), []
    for name in present:
        bad = []
        for r in items(os.path.join(EVAL, name)):
            cites = [c.strip() for c in r["gold_citations"].split("|") if c.strip()]
            probs = [(c, p) for c in cites if (p := citation_problem(c, r["version"], tags))]
            if probs or not cites:
                bad.append((r["item_id"], probs or [("", "no citations")]))
        if bad:
            detail = "; ".join(f"{i}: {p} <- {c}" for i, ps in bad[:5] for c, p in ps[:1])
            rows.append(("FAIL", f"{name}: {len(bad)} items with a citation outside data/raw ({detail})"))
        else:
            rows.append(("PASS", f"{name}: every gold citation is in data/raw"))
    return rows


def check_index(index_ids):
    if not os.path.exists(HOLDOUT):
        return [("SKIP", f"needs {rel(HOLDOUT)}")]
    chunks = os.path.join(ROOT, "data", "chunks", "chunks.jsonl")
    if index_ids:
        got, src = ids(index_ids), rel(index_ids)
    elif os.path.exists(chunks):
        got, src = set(), rel(chunks)
        for line in open(chunks, encoding="utf-8"):
            c = json.loads(line)
            if c.get("site") and c.get("question_id"):    # Stack Exchange answer chunks
                got.add((c["site"], str(c["question_id"])))
        if not got:
            return [("SKIP", f"{src} has no chunks with site and question_id")]
    else:
        return [("SKIP", "no index IDs (--index-ids) and no data/chunks/chunks.jsonl")]
    leaked = ids(HOLDOUT) & got
    if leaked:
        shown = ", ".join(f"{s}:{q}" for s, q in sorted(leaked)[:10])
        return [("FAIL", f"{len(leaked)} held-out questions in {src}: {shown}")]
    return [("PASS", f"none of {len(ids(HOLDOUT))} held-out questions is in {src} ({len(got)} questions)")]


def eval_sets():
    """{file name: rows} for the eval sets on this branch."""
    return {s: items(os.path.join(EVAL, s)) for s in SETS if os.path.exists(os.path.join(EVAL, s))}


def item_key(row):
    """(site, question_id) from an item_id like trap-stackoverflow-123 or gen-dba-456."""
    _, site, qid = row["item_id"].split("-", 2)
    return site, qid


def check_coverage():
    sets = eval_sets()
    if not sets or not os.path.exists(HOLDOUT):
        return [("SKIP", "needs an eval set and " + rel(HOLDOUT))]
    held, rows = ids(HOLDOUT), []
    for name, rs in sets.items():
        missing = [r["item_id"] for r in rs if item_key(r) not in held]
        rows.append(("FAIL", f"{name}: {len(missing)} items not in {rel(HOLDOUT)}: {', '.join(missing[:10])}") if missing
                    else ("PASS", f"{name}: all {len(rs)} items are in {rel(HOLDOUT)}"))
    return rows


def check_overlap():
    sets = eval_sets()
    if len(sets) < 2:
        return [("SKIP", "needs both eval/trap_set.csv and eval/general_set.csv")]
    both = {item_key(r) for r in sets["trap_set.csv"]} & {item_key(r) for r in sets["general_set.csv"]}
    if both:
        return [("FAIL", f"{len(both)} questions in both sets: " + ", ".join(f"{s}:{q}" for s, q in sorted(both)[:10]))]
    return [("PASS", "no question is in both the trap set and the general set")]


def format_problems(name, rs, header):
    split = "trap" if name.startswith("trap") else "general"
    probs = []
    if header != COLUMNS:
        probs.append(f"columns {header} != {COLUMNS}")
    seen = set()
    for r in rs:
        iid = r.get("item_id", "")
        if iid in seen:
            probs.append(f"{iid}: duplicate item_id")
        seen.add(iid)
        m = re.fullmatch(r"(trap|gen)-(stackoverflow|dba)-(\d+)", iid)
        if not m or m[1] != ("trap" if split == "trap" else "gen"):
            probs.append(f"{iid}: item_id is not {'trap' if split == 'trap' else 'gen'}-<site>-<question id>")
        elif m[3] not in r.get("source_post", ""):
            probs.append(f"{iid}: source_post does not link question {m[3]}")
        if r.get("system") not in VERSIONS:
            probs.append(f"{iid}: system {r.get('system')!r}")
        elif r.get("version") not in VERSIONS[r["system"]]:
            probs.append(f"{iid}: version {r.get('version')!r} for {r['system']}")
        if r.get("split") != split:
            probs.append(f"{iid}: split {r.get('split')!r} in {name}")
        if split == "trap" and r.get("trap_type") not in TRAP_TYPES:
            probs.append(f"{iid}: trap_type {r.get('trap_type')!r}")
        if split == "general" and r.get("trap_type"):
            probs.append(f"{iid}: general item with trap_type {r['trap_type']!r}")
        for col in ("question", "gold_answer", "gold_citations"):
            if not (r.get(col) or "").strip():
                probs.append(f"{iid}: empty {col}")
    return probs


def check_format():
    rows = []
    for name in SETS:
        p = os.path.join(EVAL, name)
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rs = list(reader)
            header = list(reader.fieldnames or [])
        probs = format_problems(name, rs, header)
        rows.append(("FAIL", f"{name}: {len(probs)} problems: " + "; ".join(probs[:5])) if probs
                    else ("PASS", f"{name}: {len(rs)} items, columns and values valid"))
    return rows or [("SKIP", "no eval set (eval/trap_set.csv, eval/general_set.csv) on this branch")]


def words(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


def ngrams(text):
    w = words(text)
    return {tuple(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


def tuning_questions(path, kind):
    if kind == "json":
        return [q["question"] for q in json.load(open(path, encoding="utf-8"))]
    return [line.split("\t", 1)[-1] for line in open(path, encoding="utf-8")
            if line.strip() and not line.startswith("#")]


def check_tuning():
    sets = eval_sets()
    files = [(rel_path, kind) for rel_path, kind in TUNING if os.path.exists(os.path.join(ROOT, rel_path))]
    if not sets or not files:
        return [("SKIP", "needs an eval set and a tuning question file ("
                 + ", ".join(p for p, _ in TUNING) + ")")]
    titles = {r["item_id"]: ngrams(r["question"].split("\n", 1)[0]) for rs in sets.values() for r in rs}
    rows = []
    for rel_path, kind in files:
        hits = []
        for q in tuning_questions(os.path.join(ROOT, rel_path), kind):
            g = ngrams(q)
            hits += [(q, iid) for iid, t in titles.items() if g & t]
        rows.append(("FAIL", f"{rel_path}: {len(hits)} questions share {NGRAM} words with an eval title: "
                     + "; ".join(f"{q[:50]!r} ~ {iid}" for q, iid in hits[:5])) if hits
                    else ("PASS", f"{rel_path}: no question shares {NGRAM} words with any of {len(titles)} eval titles"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--index-ids", help="CSV of (site, question_id) in the built index")
    args = ap.parse_args()
    failed = False
    for name, rows in (("hashes", check_hashes()), ("holdout", check_holdout()),
                       ("citations", check_citations()), ("index", check_index(args.index_ids)),
                       ("coverage", check_coverage()), ("overlap", check_overlap()),
                       ("format", check_format()), ("tuning", check_tuning())):
        for status, msg in rows:
            print(f"{status:4}  {name:9}  {msg}")
            failed |= status == "FAIL"
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
