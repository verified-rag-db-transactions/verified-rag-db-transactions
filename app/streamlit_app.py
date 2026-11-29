"""Streamlit front end (task D4): ask a question, get an answer with clickable citations.

    streamlit run app/streamlit_app.py

Every [n] in the answer links to its source (doc section, GitHub lines at the
pinned commit, or Stack Exchange answer), and each source shows the passage the
model saw.
"""
import re
import time

import streamlit as st

import config
import pipeline
import telemetry
from llm import LLM
from retrieval import BM25Retriever

st.set_page_config(page_title="Verified RAG: DB Transactions", page_icon="🗄️", layout="wide")

SYSTEMS = {"Any": None, "PostgreSQL": "postgresql", "SQLite": "sqlite"}
EXAMPLES = [
    "What is the default transaction isolation level in PostgreSQL?",
    "Does SQLite support SERIALIZABLE isolation?",
    "What happens to a savepoint after ROLLBACK TO in SQLite?",
    "How does PostgreSQL detect serialization failures?",
]


@st.cache_resource(show_spinner="Loading the index...")
def get_retriever():
    return BM25Retriever.from_file(config.CHUNKS_PATH)


@st.cache_resource
def get_llm():
    return LLM()


def linkify(answer, sources):
    """Turn [n] and [n, m] markers into markdown links to each source."""
    by_n = {s["n"]: s for s in sources}

    def repl(m):
        parts = []
        for part in m.group(1).split(","):
            n = int(part)
            s = by_n.get(n)
            parts.append(f"[\\[{n}\\]]({s['url']} \"{source_tooltip(s)}\")" if s else f"\\[{n}\\]")
        return "".join(parts)

    return pipeline.CITE.sub(repl, answer)


def source_tooltip(s):
    return re.sub(r'["\n]', " ", f"{pipeline.source_label(s)}: {s['title']}")


def render_source(s, cited):
    where = s.get("section") or ", ".join(s.get("symbols") or [])
    title = f"[{s['n']}] {pipeline.source_label(s)} · {s['title']}"
    if where and where != s["title"]:
        title += f" › {where}"
    with st.expander(title, expanded=False):
        meta = [f"[Open source ↗]({s['url']})"]
        if s["source_type"] == "stackexchange":
            author = f"[{s['author']}]({s['author_url']})" if s.get("author_url") else s.get("author") or "unknown"
            meta.append(f"answer by {author}")
            meta.append(f"score {s.get('score')}" + (" · accepted" if s.get("is_accepted") else ""))
        if s["source_type"] == "code" and s.get("tag"):
            meta.append(f"`{s['tag']}` lines {s['line_start']}-{s['line_end']}")
        meta.append(s.get("license") or "")
        if not cited:
            meta.append("_retrieved, not cited_")
        st.markdown(" · ".join(m for m in meta if m))
        if s["source_type"] == "code":
            st.code(s["text"], language="c", line_numbers=False)
        else:
            st.markdown(s["text"])


def render_answer(result):
    st.markdown(linkify(result["answer"], result["sources"]))
    cited_ns = {c["n"] for c in result["citations"]}
    if result["citations"]:
        st.markdown("**Sources**")
        for s in result["citations"]:
            render_source(s, cited=True)
    else:
        st.warning("The answer cites no sources.")
    others = [s for s in result["sources"] if s["n"] not in cited_ns]
    if others:
        with st.popover(f"Other retrieved passages ({len(others)})"):
            for s in others:
                render_source(s, cited=False)
    log = result.get("log", {})
    st.caption(
        f"{log.get('total_tokens')} tokens ({log.get('prompt_tokens')} in / {log.get('completion_tokens')} out) · "
        f"LLM {log.get('llm_s')} s · retrieval {log.get('retrieval_s')} s · ~${log.get('est_cost_usd')}"
    )


def show_turn(turn):
    if "result" in turn:
        render_answer(turn["result"])
    else:
        st.error(turn["error"])


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    system_name = st.radio("Database", list(SYSTEMS), horizontal=True)
    k = st.slider("Passages retrieved", 3, 10, 6)
    st.divider()
    st.caption(f"Model: `{config.LLM_MODEL}`, self-hosted on Cloud Run (L4)")
    if st.button("Check endpoint"):
        with st.spinner("Pinging the LLM server..."):
            up = get_llm().health()
        if up:
            st.success("LLM server is warm.")
        else:
            st.info("Not warm yet. The first query will start it (can take a few minutes).")
    st.caption("Retrieval: BM25 placeholder until A5. Verifier: not yet (B2).")
    if st.button("Clear chat"):
        st.session_state.history = []

# ---------- main ----------
st.title("Verified RAG for PostgreSQL & SQLite transactions")
st.caption("Answers come only from the PostgreSQL / SQLite manuals, their source code and Stack Exchange, with a link for every claim.")

if not config.LLM_API_KEY:
    st.error("VLLM_API_KEY is not set. Export it before starting the app (ask Peihan for the key).")
    st.stop()
if not config.CHUNKS_PATH.exists():
    st.error(f"No chunks at `{config.CHUNKS_PATH}`. Run `python corpus/build_chunks.py` first, or set CHUNKS_PATH.")
    st.stop()

st.session_state.setdefault("history", [])

if not st.session_state.history:
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, width="stretch"):
            st.session_state.pending = ex

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        show_turn(turn)

question = st.chat_input("Ask about transactions, isolation, locking, WAL, savepoints...") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        retriever, llm = get_retriever(), get_llm()
        t0 = time.perf_counter()
        with st.spinner("Retrieving and generating... the first query after idle can take a few minutes while the GPU starts."):
            try:
                result = telemetry.logged_answer(
                    lambda q, **kw: pipeline.answer(q, retriever, llm, **kw),
                    question, system=SYSTEMS[system_name], k=k)
                turn = {"question": question, "result": result}
            except Exception as e:  # shown to the user and logged by telemetry
                turn = {"question": question, "error": f"The LLM request failed: {type(e).__name__}: {e}"}
        show_turn(turn)
    st.session_state.history.append(turn)
