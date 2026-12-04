"""Streamlit front end (task D4): ask a question, get an answer with clickable citations.

    streamlit run app/streamlit_app.py

Every [n] in the answer links to its source (doc section, GitHub lines at the
pinned commit, or Stack Exchange answer), and each source shows the passage the
model saw.
"""
import inspect

import openai
import streamlit as st

import config
import pipeline
import telemetry
import verifier
from render import claim_rows, code_language, escape_dollars, linkify, verification_summary
from llm import LLM
from retrieval import PG_VERSIONS, load_retriever

st.set_page_config(page_title="Verified RAG: DB Transactions", page_icon="🗄️", layout="wide")

SYSTEMS = {"Any": None, "PostgreSQL": "postgresql", "SQLite": "sqlite"}
MODES = {"Plain": "plain", "Verified": "verified"}
ANSWER_FNS = {"plain": pipeline.answer, "verified": verifier.verified_answer}


def takes_version(fn):
    return "version" in inspect.signature(fn).parameters
EXAMPLES = [
    "What is the default transaction isolation level in PostgreSQL?",
    "Does SQLite support SERIALIZABLE isolation?",
    "What happens to a savepoint after ROLLBACK TO in SQLite?",
    "How does PostgreSQL detect serialization failures?",
]


RETRIEVERS = {"hybrid": "hybrid (BM25 + bge-base + MiniLM reranker, A5)",
              "bm25": "BM25 only (no index next to the chunks; run corpus/prepare_data.py for the hybrid index)"}


@st.cache_resource(show_spinner="Loading the index and the retrieval models (about 30 s after a restart)...")
def get_retriever():
    return load_retriever(config.CHUNKS_PATH)


@st.cache_resource
def get_llm():
    return LLM()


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
            st.code(s["text"], language=code_language(s), line_numbers=False)
        else:
            st.markdown(escape_dollars(s["text"]))


def render_verification(v):
    level, message = verification_summary(v)
    getattr(st, level)(message)


def render_verification_details(v):
    with st.expander(f"How it was checked ({len(v.get('attempts') or [])} attempt(s))"):
        for i, a in enumerate(v.get("attempts") or [], 1):
            st.markdown(f"**Attempt {i}** · search: `{a.get('query', '')}`")
            for issue in a.get("issues") or []:
                st.markdown(f"- ❌ {escape_dollars(issue)}")
            rows = claim_rows(a.get("claims"))
            if rows:
                st.dataframe(rows, hide_index=True, width="stretch")
            elif not a.get("issues"):
                st.caption("No cited claims to check.")
        st.caption(f"Checks per claim: supported by its source, right system/version, engine (not a driver). "
                   f"Conflict check between PostgreSQL versions: {v.get('conflict_check', 'off')}.")


def render_answer(result):
    if result.get("verification"):
        render_verification(result["verification"])
    st.markdown(linkify(result["answer"], result["sources"]))
    invalid = result.get("invalid_citations") or []
    if invalid:
        st.warning("The answer cites sources that do not exist: "
                   + ", ".join(f"[{n}]" for n in invalid) + f" (only {len(result['sources'])} were retrieved).")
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
    if result.get("verification"):
        render_verification_details(result["verification"])
    log = result.get("log", {})
    st.caption(
        f"{log.get('total_tokens')} tokens ({log.get('prompt_tokens')} in / {log.get('completion_tokens')} out) · "
        f"{log.get('mode')} · LLM {log.get('llm_s')} s · retrieval {log.get('retrieval_s')} s · ~\\${log.get('est_cost_usd')}"
    )


def show_turn(turn):
    if "result" in turn:
        render_answer(turn["result"])
    else:
        st.error(turn["error"])


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    mode = MODES[st.radio("Mode", list(MODES), horizontal=True,
                          help="Verified drafts an answer, checks every cited claim against its source (and the "
                               "database system, version and engine vs. driver), and retries with a new search if a "
                               "check fails. It takes about 1 to 2 minutes per question; plain takes about 20 s.")]
    system_name = st.radio("Database", list(SYSTEMS), horizontal=True)
    pg_version = None
    if SYSTEMS[system_name] == "postgresql":
        choice = st.radio("PostgreSQL version", ["Any", *PG_VERSIONS], horizontal=True,
                          help="Only retrieve docs and code of this version. Stack Exchange answers have no version and stay.")
        pg_version = None if choice == "Any" else choice
        if pg_version and mode == "verified" and not takes_version(verifier.verified_answer):
            st.caption("Verified mode does not take the version filter yet; it detects the version from the question.")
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
    retrieval_note = st.empty()  # filled once the retriever is loaded below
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

retriever, retriever_name = get_retriever()
retrieval_note.caption(f"Retrieval: {RETRIEVERS[retriever_name]}")
st.session_state.setdefault("history", [])

if not st.session_state.history:
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, width="stretch"):
            st.session_state.pending = ex

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(escape_dollars(turn["question"]))
    with st.chat_message("assistant"):
        show_turn(turn)

st.session_state.setdefault("n_queries", 0)
limit_reached = 0 < config.MAX_QUERIES_PER_SESSION <= st.session_state.n_queries
if limit_reached:
    st.info(f"This demo allows {config.MAX_QUERIES_PER_SESSION} questions per session to keep GPU costs down. "
            "Reload the page to start a new session.")
question = st.chat_input("Ask about transactions, isolation, locking, WAL, savepoints...",
                         disabled=limit_reached) or st.session_state.pop("pending", None)
if question and not limit_reached:
    st.session_state.n_queries += 1
    with st.chat_message("user"):
        st.markdown(escape_dollars(question))
    with st.chat_message("assistant"):
        llm = get_llm()
        wait = ("Drafting, checking each claim and retrying if needed (about 1 to 2 min)..." if mode == "verified"
                else "Retrieving and generating...")
        with st.spinner(wait + " The first question after idle can take a few minutes more while the GPU starts."):
            try:
                answer_fn = ANSWER_FNS[mode]
                result = telemetry.logged_answer(
                    lambda q, **kw: answer_fn(q, retriever, llm, **kw),
                    question, system=SYSTEMS[system_name], k=k, mode=mode,
                    version=pg_version if takes_version(answer_fn) else None)
                turn = {"question": question, "result": result}
            except openai.APIError as e:  # timeouts, connection errors and HTTP errors from the LLM server
                turn = {"question": question, "error": f"The LLM request failed: {type(e).__name__}: {e}"}
            except Exception as e:  # retrieval, prompt building or anything else; logged by telemetry
                turn = {"question": question, "error": f"The query failed: {type(e).__name__}: {e}"}
        show_turn(turn)
    st.session_state.history.append(turn)
