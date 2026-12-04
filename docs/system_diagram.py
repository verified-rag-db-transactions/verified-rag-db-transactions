"""Draw the systems diagram for the report (task D7).

    python docs/system_diagram.py        # writes docs/system_diagram.svg

Plain Python, no dependencies. Edit the boxes below when the system changes,
then re-export the PNG for the PDF (see docs/README.md).
"""
from pathlib import Path
from xml.sax.saxutils import escape

W, H = 1500, 930
FONT = "Helvetica, Arial, sans-serif"

ROLE = {  # stroke, fill
    "A": ("#2563eb", "#eff6ff"),
    "B": ("#7c3aed", "#f5f3ff"),
    "C": ("#ea580c", "#fff7ed"),
    "D": ("#059669", "#ecfdf5"),
    "-": ("#64748b", "#f8fafc"),
}

out = []


def rect(x, y, w, h, stroke, fill, dash=False, rx=10, sw=1.6):
    d = ' stroke-dasharray="7 5"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=13, weight="normal", color="#1f2937", anchor="start", italic=False):
    style = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" '
               f'text-anchor="{anchor}"{style}>{escape(s)}</text>')


def box(x, y, w, h, role, title, lines, tag=None):
    stroke, fill = ROLE[role]
    rect(x, y, w, h, stroke, fill)
    text(x + 12, y + 24, title, size=15, weight="bold", color=stroke)
    if tag:
        tw = 9 * len(tag) + 12
        rect(x + w - tw - 8, y + 9, tw, 20, stroke, "#ffffff", rx=10, sw=1)
        text(x + w - tw / 2 - 8, y + 23, tag, size=11, weight="bold", color=stroke, anchor="middle")
    for i, line in enumerate(lines):
        indent = 12 + (12 if line.startswith("  ") else 0)
        text(x + indent, y + 48 + 19 * i, line.strip(), size=13)


def arrow(points, label=None, lx=None, ly=None, both=False, dash=False, color="#475569"):
    d = "M " + " L ".join(f"{px} {py}" for px, py in points)
    extra = ' stroke-dasharray="6 4"' if dash else ""
    start = ' marker-start="url(#head-start)"' if both else ""
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"{extra}'
               f' marker-end="url(#head)"{start}/>')
    if label:
        text(lx, ly, label, size=12, color="#475569", italic=True)


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="{FONT}">')
out.append('<defs>'
           '<marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           '<path d="M0 0 L10 5 L0 10 z" fill="#475569"/></marker>'
           '<marker id="head-start" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           '<path d="M10 0 L0 5 L10 10 z" fill="#475569"/></marker>'
           '</defs>')
rect(0, 0, W, H, "#ffffff", "#ffffff", rx=0, sw=0)

# ---------- offline lane ----------
rect(20, 50, 1460, 220, "#e5e7eb", "#fafafa", rx=12)
text(36, 74, "OFFLINE  ·  built once, frozen, hash-checked", size=13, weight="bold", color="#6b7280")
text(20, 32, "Verified RAG for PostgreSQL & SQLite transactions: system overview", size=18, weight="bold")

Y, BH = 88, 165
box(40, Y, 230, BH, "A", "Sources", [
    "PostgreSQL 13 / 15 / 17 manual", "SQLite 3.54.1 docs", "C source + tests at release tags",
    "Stack Overflow + DBA SE", "  (CC BY-SA, author kept)"])
box(300, Y, 220, BH, "A", "Collect", [
    "fetch_docs · fetch_source", "fetch_stackexchange", "URL, commit, author,", "license kept per file"], tag="A1–A3")
box(550, Y, 190, BH, "A", "Frozen snapshot", [
    "data/raw/ (committed)", "256 files", "same bytes for everyone"])
box(770, Y, 200, BH, "A", "Chunk + tag", [
    "10,559 chunks", "docs 2,091 · code 4,818", "Stack Exchange 3,650", "url · system · version", "license · author"], tag="A4")
box(1000, Y, 220, BH, "A", "Index", [
    "BM25 built at load", "  (shared tokenizer)", "bge-base-en-v1.5", "10,559 × 768 embeddings", "meta.json hashes: refuse", "  a stale index"], tag="A5")
box(1250, Y, 210, BH, "C", "Test sets", [
    "trap set 82 · general 124", "held out of the index", "harness (C4–C6): LLM", "  judge, order swapped,", "  bootstrap CIs"], tag="C1–C6")
for x1, x2 in ((270, 300), (520, 550), (740, 770), (970, 1000)):
    arrow([(x1, Y + BH / 2), (x2, Y + BH / 2)])

# ---------- online lane ----------
rect(20, 300, 1460, 570, "#e5e7eb", "#fafafa", rx=12)
text(36, 324, "ONLINE  ·  per question  ·  Cloud Run, europe-west1", size=13, weight="bold", color="#6b7280")

box(40, 420, 150, 100, "-", "User / grader", ["web browser,", "no key needed"])

rect(215, 345, 925, 505, "#059669", "none", dash=True, rx=14)
text(230, 366, "Cloud Run service rag-app  ·  CPU only  ·  public URL", size=12, weight="bold", color="#059669")
box(235, 385, 240, 225, "D", "Streamlit UI", [
    "question + database filter", "answer with [n] links to:", "  doc section anchor", "  GitHub lines @ commit",
    "  Stack Exchange answer", "passage, author, license", "30 questions / session"], tag="D4")
box(510, 385, 330, 300, "B", "Answer pipeline", [
    "plain: retrieve → draft", "verified:", "  1 detect system / version", "  2 retrieve (filtered), draft [n]",
    "  3 rules: valid [n], right system + version", "  4 LLM check each claim: supported,",
    "     system_match, engine_not_driver", "  5 compare PG versions → Sources disagree",
    "  6 fail → rewrite query, retry ≤ 2;", "     stop if same passages (90 s budget)",
    "same output shape in both modes"], tag="B1–B3")
box(875, 385, 245, 225, "A", "Hybrid retriever", [
    "system / version filter", "BM25 top 50", "+ dense top 50", "RRF fusion (k = 60)", "MiniLM cross-encoder",
    "  rerank top 30 → top k"], tag="A5")
box(235, 715, 605, 115, "D", "Query log (JSONL)", [
    "tokens in / out · retrieval, LLM and total latency", "GPU-seconds · estimated cost · invalid citations",
    "→ cost per query (C5) and serving numbers (report Sec 3)"], tag="D5")
text(875, 790, "chunks, index and models prepared", size=12, color="#475569", italic=True)
text(875, 808, "by A6 when the image is built", size=12, color="#475569", italic=True)

rect(1170, 345, 290, 360, "#059669", "none", dash=True, rx=14)
text(1185, 366, "Cloud Run service rag-llm", size=12, weight="bold", color="#059669")
box(1185, 385, 260, 300, "D", "Self-hosted LLM", [
    "vLLM 0.11, OpenAI API", "Qwen2.5-7B-Instruct", "bf16, pinned HF revision", "1 × NVIDIA L4 (24 GB)",
    "weights baked in,", "  offline start", "API key required", "scale to zero; min 1 on", "  demo day", "cold start ≈ 2.5–3 min"],
    tag="D2–D3")
box(1170, 735, 290, 95, "-", "Secret Manager", ["vllm-api-key, read server-side", "images: Cloud Build →", "  Artifact Registry (pinned)"])

# online arrows
arrow([(190, 470), (235, 470)], both=True)
arrow([(475, 497), (510, 497)], both=True)
arrow([(840, 497), (875, 497)], both=True)
arrow([(840, 650), (1185, 650)], both=True, label="chat completions + key", lx=880, ly=640)
arrow([(675, 685), (675, 715)])
arrow([(1315, 735), (1315, 705)])
arrow([(1170, 782), (1140, 782)])
arrow([(1060, 253), (1060, 385)], label="index + chunks", lx=1068, ly=336)
arrow([(1355, 253), (1355, 285), (700, 285), (700, 385)], dash=True,
      label="eval harness queries both modes", lx=708, ly=378)

# legend
lx, ly = 40, 900
for role, name in (("A", "A · Data & Retrieval"), ("B", "B · Verifier"), ("C", "C · Evaluation"),
                   ("D", "D · Serving & Frontend")):
    stroke, fill = ROLE[role]
    rect(lx, ly - 13, 16, 16, stroke, fill, rx=3)
    text(lx + 24, ly, name, size=13)
    lx += 220
rect(lx, ly - 13, 30, 16, "#059669", "none", dash=True, rx=3)
text(lx + 38, ly, "Cloud Run service", size=13)

out.append("</svg>")
Path(__file__).with_name("system_diagram.svg").write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote docs/system_diagram.svg")
