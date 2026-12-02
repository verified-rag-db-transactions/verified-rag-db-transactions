# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Shared helpers for the raw corpus fetch scripts."""
import csv
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "corpus" / "sources.csv"
RAW = ROOT / "data" / "raw"
UA = "cs6120-corpus/0.1"
LOG_COLS = ("fetched_at_utc,system,version,pin,url,local_path,bytes,"
            "sha256,license,status").split(",")

_last = 0.0


def read_sources(*kinds):
    with open(SOURCES, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["kind"] in kinds]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def get(url):
    """GET with at most one request per second. Returns (bytes, status)."""
    global _last
    wait = 1.0 - (time.monotonic() - _last)
    if wait > 0:
        time.sleep(wait)
    _last = time.monotonic()
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
    except requests.RequestException as e:
        return b"", f"error: {type(e).__name__}"
    if r.status_code != 200:
        return b"", f"error: HTTP {r.status_code}"
    if r.history:  # a redirect would store another page under this URL
        return b"", f"error: redirected to {r.url}"
    if not r.content:
        return b"", "error: empty body"
    return r.content, "ok"


def log(logfile, row, local, data, status):
    new = not logfile.exists()
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with open(logfile, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(LOG_COLS)
        w.writerow([datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    row["system"], row["version"], row["pin"], row["url"],
                    local, len(data), sha256(data) if data else "",
                    row["license"], status])


def read_log(logfile):
    """Latest log row per url."""
    if not logfile.exists():
        return {}
    with open(logfile, newline="", encoding="utf-8") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def doc_rel(row):
    """Path of a doc page under data/raw/docs/<system>/<version>/."""
    p = urlparse(row["url"]).path.strip("/")
    p = p.removeprefix(f"docs/{row['version']}/")
    return p if "." in p.rsplit("/", 1)[-1] else p + ".html"
