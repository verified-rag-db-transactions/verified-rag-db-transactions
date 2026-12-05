# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A7: corpus EDA. Usage: python corpus/eda.py

Reads data/chunks/chunks.jsonl, data/raw/stackexchange/answers.jsonl, the lists in corpus/ and eval/eval_holdout_ids.csv,
writes corpus/eda/eda_tables.md and four figures, each as a PNG (static, for the report) and an HTML
(interactive). PNG export needs kaleido and a Chromium; if kaleido cannot find one, set BROWSER_PATH. Output is deterministic: running it twice
gives the same bytes. It fails if the corpus differs from the numbers the checks report, or if the Stack Exchange
split differs from the one eval/eval_holdout_ids.csv gives (251 held-out answers from 126 questions, 94 excluded).
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "corpus" / "eda"


def read_csv(name):
    with open(ROOT / "corpus" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


chunks = read_jsonl(ROOT / "data" / "chunks" / "chunks.jsonl")
answers = read_jsonl(RAW / "stackexchange" / "answers.jsonl")
indexed = read_csv("stackexchange_ids.csv")
recut = read_csv("stackexchange_holdout_ids.csv")  # the 103-answer trap-set re-cut, a subset of the final hold-out
with open(ROOT / "eval" / "eval_holdout_ids.csv", newline="", encoding="utf-8") as f:
    held_q = {(r["site"], int(r["question_id"])) for r in csv.DictReader(f)}  # final eval hold-out (#45)
# held out = every collected answer whose question is on the final hold-out list; string fields as in the CSVs
heldout = [{**a, "answer_id": str(a["answer_id"]), "is_accepted": str(a["is_accepted"])}
           for a in answers if (a["site"], a["question_id"]) in held_q]
held_q_collected = {(a["site"], int(a["question_id"])) for a in heldout}
sources = read_csv("sources.csv")
manifest = read_csv("code_manifest.csv")

# ---- the EDA fails if the data changes: totals from check_chunks.py, check_stackexchange.py, check_raw.py;
# the held-out split (251 answers, 126 questions, 94 excluded) comes from eval/eval_holdout_ids.csv, not from a check
by_type = Counter(c["source_type"] for c in chunks)
assert len(chunks) == 10559, len(chunks)
assert by_type == {"doc": 2091, "code": 4818, "stackexchange": 3650}, by_type
assert len(answers) == 3270 and len(indexed) == 2925 and len(heldout) == 251, (len(answers), len(indexed), len(heldout))
assert len(held_q) == 292 and len(held_q_collected) == 126, (len(held_q), len(held_q_collected))
assert len({a["answer_id"] for a in answers}) == len(answers)
assert {int(r["answer_id"]) for r in indexed} == {c["answer_id"] for c in chunks if c["source_type"] == "stackexchange"}
assert {int(r["answer_id"]) for r in indexed} <= {a["answer_id"] for a in answers}
assert not {int(r["answer_id"]) for r in indexed} & {int(r["answer_id"]) for r in heldout}  # no held-out answer is indexed
assert len(recut) == 103 and {int(r["answer_id"]) for r in recut} <= {int(r["answer_id"]) for r in heldout}
n_excluded = len(answers) - len(indexed) - len(heldout)
assert n_excluded == 94, n_excluded
# corpus/README.md: the 251 are the 103, the 2 near-duplicates (question 13531115) and 146 of the 240 earlier removals
near_dup = {a["answer_id"] for a in answers if (a["site"], a["question_id"]) == ("stackoverflow", 13531115)}
earlier = ({a["answer_id"] for a in answers} - {int(r["answer_id"]) for r in indexed}
           - {int(r["answer_id"]) for r in recut} - near_dup)
held_ids = {int(r["answer_id"]) for r in heldout}
assert (len(near_dup), len(earlier), len(near_dup & held_ids), len(earlier & held_ids)) == (2, 240, 2, 146)
files = sorted(p for d in ("docs", "code") for p in (RAW / d).rglob("*")
               if p.is_file() and p.name != "_ingest_log.csv")
assert len(files) == 256, len(files)
assert len(files) == len([r for r in sources if r["kind"] in ("doc", "code", "test")])

SYSTEMS = ["postgresql", "sqlite", "both"]
TYPES = ["doc", "code", "stackexchange"]
# Okabe-Ito colourblind-safe palette
BLUE, ORANGE, GREEN, VERMILION, SKY, PURPLE = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7"
SYS_COL = {"postgresql": BLUE, "sqlite": ORANGE, "both": GREEN}
TYPE_COL = {"doc": BLUE, "code": ORANGE, "stackexchange": GREEN}
vlabel = lambda v: v if v else "-"
fmt = lambda n: f"{n:,}"


def table(head, rows, right_from=1):
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---" if i < right_from else "---:" for i in range(len(head))) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


md = ["# Corpus EDA (A7)", "",
      "Written by `corpus/eda.py`. Do not edit by hand.", ""]

# ---- (1) chunks by source_type x system x version
cnt = Counter((c["source_type"], c["system"], vlabel(c["version"])) for c in chunks)
rows = [(t, s, v, fmt(n)) for (t, s, v), n in sorted(cnt.items(), key=lambda kv: (TYPES.index(kv[0][0]), SYSTEMS.index(kv[0][1]), kv[0][2]))]
rows.append(("**total**", "", "", fmt(len(chunks))))
md += ["## 1. Chunks by source type, system and version", "",
       table(["source_type", "system", "version", "chunks"], rows, 3), "",
       "Stack Exchange chunks have no version (`-`).", ""]

# ---- (2) chunk length
rows = []
for t in TYPES:
    a = np.array([len(c["text"]) for c in chunks if c["source_type"] == t])
    rows.append((t, fmt(len(a)), fmt(int(a.min())), f"{np.median(a):.1f}", f"{np.percentile(a, 90):.1f}", fmt(int(a.max()))))
a = np.array([len(c["text"]) for c in chunks])
rows.append(("all", fmt(len(a)), fmt(int(a.min())), f"{np.median(a):.1f}", f"{np.percentile(a, 90):.1f}", fmt(int(a.max()))))
md += ["## 2. Chunk length in characters of `text`", "",
       table(["source_type", "chunks", "min", "median", "p90", "max"], rows), "",
       "p90 uses linear interpolation (numpy default).", ""]

# ---- (3) Stack Exchange
n_by = lambda rs, key: Counter(key(r) for r in rs)
coll, idx, held = (n_by(answers, lambda r: (r["site"], r["system"])),
                   n_by(indexed, lambda r: (r["site"], r["system"])),
                   n_by(heldout, lambda r: (r["site"], r["system"])))
keys = sorted(set(coll) | set(idx) | set(held), key=lambda k: (k[0], SYSTEMS.index(k[1])))
rows = [(s, y, fmt(coll[(s, y)]), fmt(idx[(s, y)]), fmt(held[(s, y)]),
         fmt(coll[(s, y)] - idx[(s, y)] - held[(s, y)])) for s, y in keys]
rows.append(("**total**", "", fmt(len(answers)), fmt(len(indexed)), fmt(len(heldout)), fmt(n_excluded)))
md += ["## 3. Stack Exchange answers", "",
       "### 3a. Collected, indexed and held out, by site and system", "",
       table(["site", "system", "collected", "indexed", "held out", "excluded (label curation)"], rows, 2), "",
       "`collected` = rows of `answers.jsonl` (system as labeled there); `indexed` = `stackexchange_ids.csv`; "
       "`held out` = collected answers whose question is in `eval/eval_holdout_ids.csv` "
       f"({len(held_q_collected)} of its {len(held_q)} questions were collected); excluded = the rest.", ""]

qkey = lambda r: (r["site"], int(r["question_id"]))
rows, rows_split = [], []
for name, rs in (("indexed", indexed), ("held out", heldout)):
    sc = np.array([int(r["score"]) for r in rs])
    acc = sum(r["is_accepted"] == "True" for r in rs)
    per_q = Counter(qkey(r) for r in rs)
    acc_q = Counter(qkey(r) for r in rs if r["is_accepted"] == "True")
    assert max(acc_q.values()) == 1, name  # a question accepts at most one answer
    rows.append((name, fmt(len(rs)), int(sc.min()), f"{np.median(sc):.1f}", f"{np.percentile(sc, 90):.1f}", int(sc.max()),
                 fmt(acc), f"{100 * acc / len(rs):.1f}%", fmt(len(per_q)), f"{len(rs) / len(per_q):.2f}",
                 fmt(len(acc_q)), f"{100 * len(acc_q) / len(per_q):.1f}%"))
    split = []
    for one in (True, False):
        part = [r for r in rs if (per_q[qkey(r)] == 1) == one]
        pacc = sum(r["is_accepted"] == "True" for r in part)
        split += [fmt(len(part)), fmt(pacc), f"{100 * pacc / len(part):.1f}%"]
    rows_split.append((name, *split))
md += ["### 3b. Answer score and accepted share", "",
       table(["set", "answers", "min score", "median", "p90", "max", "accepted", "accepted share",
              "questions", "answers per question", "questions with an accepted answer", "share of questions"], rows), "",
       "Scores are integers; p90 uses linear interpolation (numpy default), so it can fall between scores. "
       "Questions are counted by (site, question_id) among the answers in each set; a question accepts at most one answer, "
       "so sets with more answers per question tend to have a lower accepted share per answer.", "",
       "Accepted share by the number of answers a question has in the set:", "",
       table(["set", "answers (1-answer questions)", "accepted", "share",
              "answers (questions with 2+)", "accepted", "share"], rows_split), ""]
lic = Counter(r["license"] for r in indexed)
licall = Counter(r["license"] for r in answers)
rows = [(k, fmt(licall[k]), fmt(lic[k])) for k in sorted(licall)]
md += ["### 3c. License counts", "",
       table(["license", "collected", "indexed"], rows), ""]
per = Counter(c["answer_id"] for c in chunks if c["source_type"] == "stackexchange")
md += [f"Indexed answers produce {fmt(sum(per.values()))} chunks "
       f"({sum(per.values()) / len(per):.2f} per answer, max {max(per.values())}).", ""]

# ---- (4) raw files and bytes by part
parts = defaultdict(lambda: [0, 0])
for p in files:
    rel = p.relative_to(RAW).parts
    kind, system, version = rel[0], rel[1], rel[2]
    parts[(kind, system, version)][0] += 1
    parts[(kind, system, version)][1] += p.stat().st_size
rows = [(k, s, v, fmt(f), fmt(b)) for (k, s, v), (f, b) in sorted(parts.items())]
tf, tb = sum(v[0] for v in parts.values()), sum(v[1] for v in parts.values())
assert (tf, tb) == (256, 10611888), (tf, tb)
rows.append(("**total**", "", "", fmt(tf), fmt(tb)))
se_bytes = (RAW / "stackexchange" / "answers.jsonl").stat().st_size
md += ["## 4. Raw files and bytes by part", "",
       table(["kind", "system", "version", "files", "bytes"], rows, 3), "",
       "Doc and code files only (docs/ and code/ without the ingest logs); the total matches `check_raw.py` "
       f"({fmt(tf)} files, {fmt(tb)} bytes). `answers.jsonl` ({fmt(se_bytes)} bytes) is not in that total.", ""]

# ---- (5) top code files by chunk count
cc = Counter((c["system"], c["version"], c["path"]) for c in chunks if c["source_type"] == "code")
assert len(cc) == len(manifest) == 118, (len(cc), len(manifest))
rows = [(s, v, p.split(f"/{v}/", 1)[1], fmt(n)) for (s, v, p), n in sorted(cc.items(), key=lambda kv: (-kv[1], kv[0]))[:15]]
md += ["## 5. Code files with the most chunks (top 15 of 118)", "",
       table(["system", "version", "file", "chunks"], rows, 3), ""]

# ---- (6) docs pages per system/version
src_pages = Counter((r["system"], r["version"]) for r in sources if r["kind"] == "doc")
dpages = defaultdict(set)
dchunks = Counter()
for c in chunks:
    if c["source_type"] == "doc":
        dpages[(c["system"], c["version"])].add(c["path"])
        dchunks[(c["system"], c["version"])] += 1
rows = [(s, v, fmt(src_pages[(s, v)]), fmt(len(dpages[(s, v)])), fmt(dchunks[(s, v)]),
         f"{dchunks[(s, v)] / len(dpages[(s, v)]):.1f}") for s, v in sorted(dpages)]
rows.append(("**total**", "", fmt(sum(src_pages.values())), fmt(sum(len(x) for x in dpages.values())),
             fmt(sum(dchunks.values())), ""))
md += ["## 6. Doc pages per system and version", "",
       table(["system", "version", "pages in sources.csv", "pages with chunks", "doc chunks", "chunks per page"], rows, 2), "",
       "The sources.csv total also counts the two license/copyright pages (`all`), which have no chunks.", ""]

OUT.mkdir(exist_ok=True)
(OUT / "eda_tables.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

# ---- figures (plotly): one PNG (1000x600, scale 2) and one HTML per figure
FONT = dict(family="Arial, Helvetica, sans-serif", size=15, color="#222222")


def base(fig, title, **kw):
    fig.update_layout(template="plotly_white", font=FONT, paper_bgcolor="white", plot_bgcolor="white",
                      title=dict(text=title, x=0.5, xanchor="center", font=dict(size=19)),
                      width=1000, height=600, margin=dict(l=80, r=40, t=100, b=70), **kw)
    return fig


def save(fig, name):
    fig.write_image(OUT / f"{name}.png", width=1000, height=600, scale=2)
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn", div_id=f"fig-{name}")


def num(x):  # 1064.5 -> "1,064.5", 751.0 -> "751"
    return f"{x:,.1f}".removesuffix(".0")


def chars(x):  # character counts in figure text, rounded half up: 1064.5 -> "1,065"
    return f"{int(x + 0.5):,}"


# 1. chunks by source and system
fig = go.Figure()
for s_ in SYSTEMS:
    v = [sum(n for (t, y, _), n in cnt.items() if t == tt and y == s_) for tt in TYPES]
    fig.add_bar(x=TYPES, y=v, name=s_ if s_ != "both" else f"both ({sum(v)} chunks)", marker_color=SYS_COL[s_],
                text=[fmt(n) if n >= 300 else "" for n in v], textposition="inside", insidetextanchor="middle",
                textfont=dict(color="white", size=16), hovertemplate="%{x}, " + s_ + ": %{y:,} chunks<extra></extra>")
for t in TYPES:
    fig.add_annotation(x=t, y=by_type[t], text=f"<b>{fmt(by_type[t])}</b>", showarrow=False, yshift=14)
base(fig, f"Code is the largest source: {fmt(by_type['code'])} of {fmt(len(chunks))} chunks", barmode="stack",
     legend=dict(title="system", x=0.02, y=0.98, traceorder="normal", bgcolor="white"))
fig.update_yaxes(title_text="chunks", range=[0, 5400], tickformat=",")
fig.update_xaxes(title_text="source type")
save(fig, "chunks_by_source_system")

# 2. chunk length histograms, one panel per source type (counts precomputed; bins of 50 characters)
edges = np.arange(0, 1501, 50)
fig = make_subplots(rows=1, cols=3, shared_yaxes=False, horizontal_spacing=0.07,
                    subplot_titles=[f"{t} ({fmt(by_type[t])})" for t in TYPES])
meds = {}
for i, t in enumerate(TYPES, 1):
    a = np.array([len(c["text"]) for c in chunks if c["source_type"] == t])
    meds[t] = float(np.median(a))
    h, _ = np.histogram(np.clip(a, 0, 1499), bins=edges)  # a 1,500-character chunk goes in the last bin
    fig.add_bar(x=edges[:-1] + 25, y=h, width=48, marker_color=TYPE_COL[t], showlegend=False, row=1, col=i,
                customdata=[f"{e}-{e + 50}" for e in edges[:-1]],
                hovertemplate="%{customdata} characters: %{y:,} chunks<extra></extra>")
    fig.add_vline(x=meds[t], line=dict(color="black", dash="dash", width=2), row=1, col=i)
    fig.add_annotation(x=meds[t], y=1.0, xref=f"x{i if i > 1 else ''}", yref=f"y{i if i > 1 else ''} domain",
                       text=f"median {chars(meds[t])}", showarrow=False, yshift=2, xshift=(-4 if meds[t] > 900 else 4),
                       xanchor="right" if meds[t] > 900 else "left", yanchor="top", font=dict(size=14),
                       bgcolor="rgba(255,255,255,0.8)")
    fig.update_xaxes(title_text="chunk length (characters)", range=[0, 1500], tickvals=[0, 500, 1000, 1500], row=1, col=i)
fig.update_yaxes(title_text="chunks per 50-character bin", row=1, col=1)
base(fig, f"Stack Exchange chunks are shorter: median {chars(meds['stackexchange'])} characters, "
          f"docs {chars(meds['doc'])}, code {chars(meds['code'])}")
fig.update_annotations(font_size=15, selector=lambda a: a.text and "chunks)" in a.text)
save(fig, "chunk_length_hist")

# 3. SE score: share of answers scoring at least x (complementary CDF), log x, linear y
si = np.array([int(r["score"]) for r in indexed])
sh = np.array([int(r["score"]) for r in heldout])
assert min(si.min(), sh.min()) >= 1
fig = go.Figure()
for a, name, col, dash in ((si, "indexed", BLUE, "solid"), (sh, "held out", VERMILION, "solid")):
    xs = np.unique(a)
    share = [100 * float((a >= x).mean()) for x in xs]
    fig.add_scatter(x=xs, y=share, mode="lines+markers", line=dict(color=col, width=3, shape="vh"),
                    marker=dict(size=5), name=f"{name} ({fmt(len(a))} answers, median {num(float(np.median(a)))})",
                    hovertemplate=name + ": %{y:.1f}% of answers have score >= %{x}<extra></extra>")
for a, col in ((si, BLUE), (sh, VERMILION)):
    m = float(np.median(a))
    fig.add_vline(x=m, line=dict(color=col, dash="dot", width=1.5))
base(fig, f"Held-out answers score higher: median {num(float(np.median(sh)))} vs {num(float(np.median(si)))} for indexed",
     legend=dict(x=0.98, y=0.98, xanchor="right", yanchor="top", bgcolor="rgba(255,255,255,0.85)"), hovermode="closest")
fig.update_xaxes(type="log", title_text="answer score x (log scale; dotted lines = medians)", dtick=1, minor=dict(showgrid=False))
fig.update_yaxes(title_text="answers with score >= x (% of set)", range=[0, 105], ticksuffix="%")
save(fig, "se_score_distribution")

# 4. chunks per PostgreSQL version, docs and code
vers = ["13", "15", "17"]
fig = go.Figure()
for t in ("doc", "code"):
    v = [cnt[(t, "postgresql", ver)] for ver in vers]
    fig.add_bar(x=[f"PostgreSQL {x}" for x in vers], y=v, name=t, marker_color=TYPE_COL[t],
                text=[fmt(n) for n in v], textposition="outside", cliponaxis=False,
                hovertemplate="%{x}, " + t + ": %{y:,} chunks<extra></extra>")
d = {ver: cnt[("doc", "postgresql", ver)] for ver in vers}
base(fig, f"PostgreSQL 17 has more doc chunks ({d['17']}) than 13 ({d['13']}) or 15 ({d['15']}); code is similar",
     barmode="group", legend=dict(x=0.02, y=0.98, bgcolor="white"))
fig.update_yaxes(title_text="chunks", range=[0, 1350], tickformat=",")
fig.update_xaxes(title_text="PostgreSQL version")
save(fig, "chunks_per_pg_version")
print("wrote", OUT / "eda_tables.md", "and 4 figures (PNG + HTML)")
