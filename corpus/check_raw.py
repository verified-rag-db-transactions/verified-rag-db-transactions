# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Self-check for the raw corpus. Usage: python corpus/check_raw.py"""
import csv
from collections import defaultdict

from common import ROOT, RAW, doc_rel, read_log, read_sources, sha256
from fetch_source import BLOB, PINS, SQLITE_FOSSIL, functions

# the function list keeps definitions only, not prototypes or macro calls
SAMPLE = "static void f(int a,\n    int b);\nM(x,\n  y);\nstatic int g(void){\n}\nstatic void\nf(int a,\n  int b)\n{\n}\n"
SAMPLE += "static bool\nh(int *n)\t/* output (argument) */\n{\n}\n"
SAMPLE += "int one(void){ return X(1); }\nstatic void\nLOCK_PRINT(const char *w)\n{\n}\n"
assert functions(SAMPLE) == "g;f;h;one;LOCK_PRINT", functions(SAMPLE)

stats = defaultdict(lambda: [0, 0, 0])  # (kind, system, version) -> ok, failed, bytes
logs = {"doc": read_log(RAW / "docs" / "_ingest_log.csv"),
        "code": read_log(RAW / "code" / "_ingest_log.csv")}
for r in read_sources("doc", "code", "test"):
    if r["kind"] == "doc":
        path, url, log = RAW / "docs" / r["system"] / r["version"] / doc_rel(r), r["url"], logs["doc"]
    else:
        repo, _, p = BLOB.match(r["url"]).groups()
        path = RAW / "code" / r["system"] / r["version"] / p
        url, log = f"https://raw.githubusercontent.com/{repo}/{r['pin']}/{p}", logs["code"]
    s = stats[("code" if r["kind"] != "doc" else "doc", r["system"], r["version"])]
    if path.exists():
        assert path.stat().st_size > 0, f"empty file {path}"
        s[0] += 1
        s[2] += path.stat().st_size
    else:
        assert url in log and log[url]["status"] != "ok", f"neither file nor failure logged: {url}"
        s[1] += 1

with open(ROOT / "corpus" / "code_manifest.csv", newline="", encoding="utf-8") as f:
    man = list(csv.DictReader(f))
for m in man:
    assert PINS[m["tag"]] == m["commit"], f"commit != pin for {m['path']}"
    data = (RAW / "code" / m["system"] / m["version"] / m["path"]).read_bytes()
    assert len(data) == int(m["bytes"]) and sha256(data) == m["sha256"], f"manifest stale: {m['path']}"
pin = (RAW / "code" / "sqlite" / "3.54.1" / "_PIN.txt").read_text()
assert SQLITE_FOSSIL in pin and PINS["version-3.54.1"] in pin
assert len(man) == sum(v[0] for k, v in stats.items() if k[0] == "code")

for (kind, system, ver), (ok, bad, size) in sorted(stats.items()):
    print(f"{kind:5} {system:10} {ver:7} ok={ok:3} failed={bad:2} bytes={size}")
print("total ok", sum(v[0] for v in stats.values()), "failed", sum(v[1] for v in stats.values()),
      "bytes", sum(v[2] for v in stats.values()))
print("check_raw passed")
