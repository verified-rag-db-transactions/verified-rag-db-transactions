# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A2: download pinned source and test files, write corpus/code_manifest.csv.

Usage: python corpus/fetch_source.py [--force] [--limit N]
"""
import argparse
import csv
import re
import subprocess

from common import ROOT, RAW, get, log, read_sources, sha256

LOG = RAW / "code" / "_ingest_log.csv"
MANIFEST = ROOT / "corpus" / "code_manifest.csv"
COLS = "system,version,tag,commit,path,url,bytes,sha256,functions".split(",")
# tag -> expected commit, checked against git ls-remote
PINS = {
    "REL_17_12": "702b3dc86d35bcc08c8e23cffa3c4d9fe9d32c85",
    "REL_15_20": "6a84c5137e820f46f0123276f546eec5b9a56e70",
    "REL_13_23": "89df812eb890814b105d871185935b580478e660",
    "version-3.54.1": "57520227c95396ce39ba6ecaac8d475b78dd3964",
}

BLOB = re.compile(r"https://github\.com/([^/]+/[^/]+)/blob/([^/]+)/(.+)")
# candidate: a name at column 0 (after an optional return type) followed by "("
FUNC = re.compile(r"^(?:[A-Za-z_][\w \t\*]*?[ \t\*])?([A-Za-z_]\w*)[ \t]*\(")
SKIP = {"if", "while", "for", "switch", "return", "sizeof", "defined", "else", "do"}


def functions(text):
    """Top-level function definitions: the parameter list must be followed by '{',
    so multi-line prototypes and macro calls (ending in ';') are skipped."""
    lines = text.splitlines()
    names = []
    for i, line in enumerate(lines):
        if not (line[:1].isalpha() or line[:1] == "_"):
            continue
        m = FUNC.match(line)
        if not m or m[1] in SKIP or m[1] in names:
            continue
        rest = re.sub(r"/\*.*?\*/|//[^\n]*", " ", "\n".join(lines[i:i + 40])[m.end(1):], flags=re.S)
        depth = 0
        for j, ch in enumerate(rest):
            depth += (ch == "(") - (ch == ")")
            if ch == ")" and depth == 0:
                if rest[j + 1:].lstrip().startswith("{"):
                    names.append(m[1])
                break
    return ";".join(names)


def resolve(repo, tag):
    ref = f"refs/tags/{tag}"
    out = subprocess.run(["git", "ls-remote", f"https://github.com/{repo}.git", ref, ref + "^{}"],
                         capture_output=True, text=True, check=True).stdout.split()
    refs = dict(zip(out[1::2], out[0::2]))
    return refs.get(ref + "^{}") or refs[ref]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="refetch existing files")
    ap.add_argument("--limit", type=int, default=0, help="stop after N downloads")
    args = ap.parse_args()

    rows = read_sources("code", "test")
    commits = {}
    for r in rows:
        repo, tag, _ = BLOB.match(r["url"]).groups()
        if tag not in commits:
            commits[tag] = resolve(repo, tag)
            assert commits[tag] == PINS[tag], f"{tag}: ls-remote {commits[tag]} != {PINS[tag]}"
        assert r["pin"] == commits[tag], f"sources.csv pin mismatch for {r['url']}"
    print("tags ok:", ", ".join(f"{t}={c[:10]}" for t, c in commits.items()))
    # a file is current when the manifest lists it at its pin with the same bytes;
    # a missing file, another commit or edited bytes means it is fetched again
    current = {}
    if MANIFEST.exists():
        with open(MANIFEST, newline="", encoding="utf-8") as f:
            current = {(m["system"], m["version"], m["path"]): m for m in csv.DictReader(f)}
    failed = set()
    partial = False
    done = bad = 0
    def target(r):
        return RAW / "code" / r["system"] / r["version"] / BLOB.match(r["url"])[3]

    def needed(r):
        m = current.get((r["system"], r["version"], BLOB.match(r["url"])[3]))
        out = target(r)
        return args.force or not (m and m["commit"] == r["pin"] and out.exists()
                                  and sha256(out.read_bytes()) == m["sha256"])

    for i, r in enumerate(rows):
        repo, tag, path = BLOB.match(r["url"]).groups()
        out = target(r)
        if not needed(r):
            continue
        data, status = get(f"https://raw.githubusercontent.com/{repo}/{r['pin']}/{path}")
        local = out.relative_to(ROOT).as_posix()
        if status == "ok":
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            done += 1
        else:
            # a failed refetch keeps the old file; log its size and hash
            local, bad = (local if out.exists() else ""), bad + 1
            data = out.read_bytes() if out.exists() else b""
            failed.add(r["version"])
        log(LOG, {**r, "url": f"https://raw.githubusercontent.com/{repo}/{r['pin']}/{path}"},
            local, data, status)
        print(status, path)
        if args.limit and done + bad >= args.limit:
            partial = any(needed(x) for x in rows[i + 1:])
            break
    print(f"downloaded {done}, failed {bad}")
    if failed or partial:
        raise SystemExit(f"not rewriting the manifest: {'--limit run' if partial else ''} "
                         f"versions {sorted(failed)} are not fully at their pin")

    # manifest covers every file now on disk
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        for r in rows:
            _, tag, path = BLOB.match(r["url"]).groups()
            p = RAW / "code" / r["system"] / r["version"] / path
            if not p.exists():
                continue
            data = p.read_bytes()
            fn = functions(data.decode("utf-8", "replace")) if r["kind"] == "code" and path.endswith(".c") else ""
            w.writerow([r["system"], r["version"], tag, r["pin"], path, r["url"],
                        len(data), sha256(data), fn])


if __name__ == "__main__":
    main()
