# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Self-check for the raw corpus. Usage: python corpus/check_raw.py"""
import csv
from collections import defaultdict

from common import ROOT, RAW, doc_rel, read_log, read_sources, sha256
from fetch_source import BLOB, PINS, functions

# the function list keeps definitions only, not prototypes or macro calls
SAMPLE = "static void f(int a,\n    int b);\nM(x,\n  y);\nstatic int g(void){\n}\nstatic void\nf(int a,\n  int b)\n{\n}\n"
SAMPLE += "static bool\nh(int *n)\t/* output (argument) */\n{\n}\n"
SAMPLE += "int one(void){ return X(1); }\nstatic void\nLOCK_PRINT(const char *w)\n{\n}\n"
assert functions(SAMPLE) == "g;f;h;one;LOCK_PRINT", functions(SAMPLE)

stats = defaultdict(lambda: [0, 0, 0])  # (kind, system, version) -> ok, failed, bytes
logs = {"doc": read_log(RAW / "docs" / "_ingest_log.csv"),
        "code": read_log(RAW / "code" / "_ingest_log.csv")}
listed = set()
for r in read_sources("doc", "code", "test"):
    if r["kind"] == "doc":
        path, url, log = RAW / "docs" / r["system"] / r["version"] / doc_rel(r), r["url"], logs["doc"]
    else:
        repo, _, p = BLOB.match(r["url"]).groups()
        path = RAW / "code" / r["system"] / r["version"] / p
        url, log = f"https://raw.githubusercontent.com/{repo}/{r['pin']}/{p}", logs["code"]
    listed.add(path)
    s = stats[("code" if r["kind"] != "doc" else "doc", r["system"], r["version"])]
    if path.exists():
        assert path.stat().st_size > 0, f"empty file {path}"
        s[0] += 1
        s[2] += path.stat().st_size
        if r["kind"] == "doc":   # code files are checked against code_manifest.csv below
            data, row = path.read_bytes(), log.get(url)
            assert row and row["local_path"] == path.relative_to(ROOT).as_posix() \
                and int(row["bytes"]) == len(data) and row["sha256"] == sha256(data), \
                f"doc file differs from its latest ingest log row: {url}"
            # a failed --force refetch keeps the old file and logs it with an error status
            assert row["status"] == "ok", f"latest fetch of {url} failed ({row['status']}); the kept file is the older copy"
    else:
        assert url in log and log[url]["status"] != "ok", f"neither file nor failure logged: {url}"
        s[1] += 1

# docs/ and code/ hold only the sources in sources.csv and their two ingest logs: no marker,
# cache or stray files (stackexchange/ is checked by check_stackexchange.py)
logs_ok = {RAW / "docs" / "_ingest_log.csv", RAW / "code" / "_ingest_log.csv"}
unlisted = sorted(p.relative_to(ROOT).as_posix() for d in ("docs", "code") for p in (RAW / d).rglob("*")
                  if p.is_file() and p not in logs_ok and p not in listed)
assert not unlisted, f"files under data/raw/ not in sources.csv: {unlisted}"

with open(ROOT / "corpus" / "code_manifest.csv", newline="", encoding="utf-8") as f:
    man = list(csv.DictReader(f))
for m in man:
    assert PINS[m["tag"]] == m["commit"], f"commit != pin for {m['path']}"
    data = (RAW / "code" / m["system"] / m["version"] / m["path"]).read_bytes()
    assert len(data) == int(m["bytes"]) and sha256(data) == m["sha256"], f"manifest stale: {m['path']}"
assert len(man) == sum(v[0] for k, v in stats.items() if k[0] == "code")

for (kind, system, ver), (ok, bad, size) in sorted(stats.items()):
    print(f"{kind:5} {system:10} {ver:7} ok={ok:3} failed={bad:2} bytes={size}")
print("total ok", sum(v[0] for v in stats.values()), "failed", sum(v[1] for v in stats.values()),
      "bytes", sum(v[2] for v in stats.values()))
print("check_raw passed")
