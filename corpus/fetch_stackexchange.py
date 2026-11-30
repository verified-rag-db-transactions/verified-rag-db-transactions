# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Collect Stack Exchange answers about PostgreSQL and SQLite transactions.

Usage:
  python corpus/fetch_stackexchange.py verify       # tag names + filter (few calls)
  python corpus/fetch_stackexchange.py run [PAGES]  # PAGES = max list pages per pair

Every raw response is cached by URL, so a rerun replays the cache for free
and only spends quota on new URLs. The cache is the resume state.
"""
import csv
import datetime as dt
import hashlib
import html
import json
import pathlib
import sys
import time

import requests

OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" / "stackexchange"
CACHE = OUT / "api_cache"
API = "https://api.stackexchange.com/2.3"
UA = "cs6120-corpus/0.1"
STOP_AT = 30      # stop when this much quota is left
TARGET = 5000     # stop starting new batches at this many answers
HARD_MAX = 6000
DOMAIN = {"dba": "dba.stackexchange.com", "stackoverflow": "stackoverflow.com"}

# Tag names confirmed with /tags/{tags}/info (see verify).
PAIRS = {
    "dba": [("postgresql", t) for t in
            ("transaction", "isolation-level", "locking", "mvcc", "deadlock", "concurrency")]
           + [("sqlite", "transaction"), ("sqlite", "locking"), ("sqlite", "write-ahead-logging")]
           + [("postgresql", t) for t in ("rollback", "acid", "savepoint", "vacuum")],
    "stackoverflow": [("postgresql", t) for t in
                      ("transactions", "isolation-level", "transaction-isolation", "locking", "mvcc",
                       "deadlock", "concurrency")]
                     + [("sqlite", "transactions"), ("sqlite", "locking"), ("sqlite", "wal")]
                     + [("postgresql", t) for t in
                        ("serializable", "database-deadlocks", "locks", "optimistic-locking",
                         "pessimistic-locking", "select-for-update", "isolation", "two-phase-commit",
                         "commit", "rollback", "race-condition", "vacuum")]
                     + [("sqlite", t) for t in
                        ("concurrency", "multithreading", "commit", "rollback", "deadlock", "locks")],
}
CANDIDATES = ("transactions;transaction;isolation-level;transaction-isolation;locking;mvcc;"
              "deadlock;concurrency;wal;write-ahead-logging;postgresql;sqlite")
FILTER_FIELDS = (
    "answer.answer_id;answer.question_id;answer.body;answer.link;answer.score;answer.is_accepted;"
    "answer.creation_date;answer.last_edit_date;answer.content_license;answer.title;answer.tags;"
    "answer.owner;shallow_user.display_name;shallow_user.link;shallow_user.user_type;"
    "question.question_id;question.answer_count;question.score;"
    ".items;.has_more;.total;.quota_remaining;.quota_max;.backoff;.error_id;.error_message"
)

quota = None
next_ok = 0.0


class Stop(Exception):
    pass


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_call(url, status, items, quota_left, hit, at=None):
    new = not (OUT / "_ingest_log.csv").exists()
    with open(OUT / "_ingest_log.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["fetched_at_utc", "url_without_key", "status", "items", "quota_remaining", "cache_hit"])
        w.writerow([at or now(), url, status, items, quota_left, int(hit)])


def get(path, **params):
    """GET one API URL through the cache. Returns (body, fetched_at_utc)."""
    global quota, next_ok
    url = f"{API}{path}?" + "&".join(f"{k}={v}" for k, v in params.items())
    f = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".json")
    if f.exists():
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            # cache hits carry the original fetch time, not the replay time
            log_call(url, 200, len(d["body"]["items"]), "", True, d["fetched_at_utc"])
            return d["body"], d["fetched_at_utc"]
        except (ValueError, KeyError):
            pass  # broken cache file: refetch and overwrite it
    if quota is not None and quota <= STOP_AT:
        raise Stop(f"quota_remaining {quota} <= {STOP_AT}")
    time.sleep(max(0.0, next_ok - time.time()) + 0.25)
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
    except requests.RequestException as e:
        raise Stop(f"network error: {e}")
    try:
        body = r.json()
    except ValueError:
        body = {}
    quota = body.get("quota_remaining", quota)
    log_call(url, r.status_code, len(body.get("items", [])), quota if quota is not None else "", False)
    if r.status_code != 200:
        raise Stop(f"HTTP {r.status_code} {body.get('error_message', '')}")
    next_ok = time.time() + body.get("backoff", 0)
    if "items" not in body:
        raise Stop(f"response without items: {url}")
    at = now()
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"url": url, "fetched_at_utc": at, "body": body}), encoding="utf-8")
    tmp.replace(f)
    return body, at


def make_filter():
    b, _ = get("/filters/create", include=FILTER_FIELDS, base="none", unsafe="false")
    return b["items"][0]["filter"]


def verify():
    for site in DOMAIN:
        b, _ = get(f"/tags/{CANDIDATES}/info", site=site, pagesize=100)
        print(site, "tags found:", {t["name"]: t["count"] for t in b["items"]})
    flt = make_filter()
    print("filter:", flt)
    b, _ = get("/questions", tagged="sqlite;wal", sort="votes", order="desc", site="dba", pagesize=100, page=1, filter=flt)
    print("pagesize=100 probe: items", len(b["items"]), "total", b.get("total"), "quota", b["quota_remaining"])


def more(b, page):
    # has_more can be false while total says otherwise (seen on page 3 of 10), so trust total
    return b["has_more"] or page * 100 < b.get("total", 0)


def license_for(a):
    if a.get("content_license"):
        return a["content_license"]
    d = a["creation_date"]
    if d >= 1525219200:      # 2018-05-02
        return "CC BY-SA 4.0"
    if d >= 1302220800:      # 2011-04-08
        return "CC BY-SA 3.0"
    return "CC BY-SA 2.5"


def row(site, a, fetched):
    tags = a.get("tags", [])
    have = set(tags) | ({"transactions"} if "transactional" in tags else set())  # SO tag synonym
    pairs = [";".join(p) for p in PAIRS[site] if set(p) <= have]
    o = a.get("owner", {})
    systems = [s for s in ("postgresql", "sqlite") if s in tags]
    return {
        "site": site, "answer_id": a["answer_id"], "question_id": a["question_id"],
        "question_title": html.unescape(a.get("title", "")), "question_tags": tags,
        "body_html": a["body"], "score": a["score"], "is_accepted": a["is_accepted"],
        "creation_date": a["creation_date"], "last_edit_date": a.get("last_edit_date"),
        "author_name": html.unescape(o.get("display_name") or "anonymous"),
        "author_profile_url": o.get("link"),
        "answer_url": f"https://{DOMAIN[site]}/a/{a['answer_id']}",
        "license": license_for(a), "system": {1: systems[0], 2: "both"}.get(len(systems)), "systems": systems,
        "tag_pairs": pairs, "fetched_at_utc": fetched,
    }


def write_out(answers, why):
    # over the cap, drop the lowest-scored answers, then keep a stable order
    rows = sorted(answers.values(), key=lambda r: -r["score"])[:HARD_MAX]
    rows.sort(key=lambda r: (r["site"], r["answer_id"]))
    out = OUT / "answers.jsonl"
    complete = why.startswith(("target", "all pairs"))
    if not complete and out.exists() and len(rows) < sum(1 for _ in open(out, encoding="utf-8")):
        print(f"stopped early ({why}); kept the larger existing answers.jsonl, rerun to resume")
        return
    tmp = OUT / "answers.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(OUT / "answers.jsonl")
    left = quota  # None when this run made no live call (quota unknown)
    (OUT / "_progress.json").write_text(json.dumps(
        {"answers": len(rows), "quota_remaining": left, "stopped": why, "at": now()}, indent=1), encoding="utf-8")
    print(f"wrote {len(rows)} answers; quota_remaining={left}; {why}")


def run(max_pages):
    CACHE.mkdir(parents=True, exist_ok=True)
    flt = make_filter()
    answers, seen_q, live = {}, set(), [(s, p) for s, ps in PAIRS.items() for p in ps]
    why = "all pairs exhausted"
    try:
        # round-robin by list page so each pair is covered before any goes deep
        for page in range(1, max_pages + 1):
            for site, pair in list(live):
                b, _ = get("/questions", tagged=";".join(pair), sort="votes", order="desc",
                           site=site, pagesize=100, page=page, filter=flt)
                if not more(b, page):
                    live.remove((site, pair))
                # question ids are numbered per site
                ids = [q["question_id"] for q in b["items"]
                       if q.get("answer_count", 0) > 0 and (site, q["question_id"]) not in seen_q]
                seen_q.update((site, i) for i in ids)
                for k in range(0, len(ids), 100):
                    n = 1
                    while True:
                        ab, at = get(f"/questions/{';'.join(map(str, ids[k:k + 100]))}/answers", site=site,
                                     sort="votes", order="desc", min=1, pagesize=100, page=n, filter=flt)
                        for a in ab["items"]:
                            if a["score"] >= 1:
                                answers.setdefault((site, a["answer_id"]), row(site, a, at))
                        if not more(ab, n):
                            break
                        n += 1
                print(f"p{page} {site} {'+'.join(pair)}: total={b.get('total')} answers={len(answers)} quota={quota}", flush=True)
                if len(answers) >= TARGET:
                    raise Stop(f"target {TARGET} reached")
            if not live:
                break
        else:
            why = f"page cap {max_pages} reached"
    except Stop as e:
        why = str(e)
    write_out(answers, why)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:2] == ["verify"]:
        try:
            verify()
        except Stop as e:
            print("stopped:", e)
    elif sys.argv[1:2] == ["run"]:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    else:
        print(__doc__)
