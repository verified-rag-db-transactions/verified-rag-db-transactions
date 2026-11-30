# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A1: download raw HTML of every doc page in sources.csv.

Usage: python corpus/fetch_docs.py [--force] [--limit N]
"""
import argparse

from common import RAW, get, log, doc_rel, read_sources

LOG = RAW / "docs" / "_ingest_log.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="refetch existing files")
    ap.add_argument("--limit", type=int, default=0, help="stop after N downloads")
    args = ap.parse_args()
    done = bad = 0
    for row in read_sources("doc"):
        rel = doc_rel(row)
        out = RAW / "docs" / row["system"] / row["version"] / rel
        local = out.relative_to(RAW.parent.parent).as_posix()
        if out.exists() and not args.force:
            continue
        data, status = get(row["url"])
        if status == "ok":
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            done += 1
        else:
            # a failed --force refetch keeps the old file; log its size and hash
            local, bad = (local if out.exists() else ""), bad + 1
            data = out.read_bytes() if out.exists() else b""
        log(LOG, row, local, data, status)
        print(status, row["url"])
        if args.limit and done + bad >= args.limit:
            break
    print(f"downloaded {done}, failed {bad}")


if __name__ == "__main__":
    main()
