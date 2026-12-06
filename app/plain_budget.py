"""B4: plain mode with the same token budget as verified mode.

Verified mode spends extra tokens on checks and retries. The fair baseline spends the same tokens on more evidence:
one draft call that reads as many retrieved passages as fit in the budget, with no checks.

The budget is set once, from the development questions only (see b_eval/run_budget.py), never from the test sets.
The LLM quote step of the eval format is added to both modes alike, so it is not part of this budget.
"""
import time

import pipeline

CHARS_PER_TOKEN = 4.5     # measured 4.4 to 5.1 (mean 4.8) on the dev prompts; lower means fewer passages, so the budget is not exceeded
COMPLETION_RESERVE = 250  # tokens kept for the answer (plain mode wrote 214 on average on the dev questions)


def pack(sources, budget_tokens, question, chars_per_token=CHARS_PER_TOKEN, reserve=COMPLETION_RESERVE):
    """The longest prefix of sources whose estimated prompt fits budget_tokens - reserve (at least one source)."""
    allowed = budget_tokens - reserve
    best = 1
    for n in range(1, len(sources) + 1):
        chars = sum(len(m["content"]) for m in pipeline.build_messages(question, sources[:n]))
        if chars / chars_per_token > allowed:
            break
        best = n
    return sources[:best]


def budget_answer(question, retriever, llm, token_budget, k_max=30, system=None, version=None, max_tokens=512):
    """pipeline.answer with as many passages as fit token_budget. Same result shape, plus mode and budget."""
    t0 = time.perf_counter()
    kw = {"version": version} if version else {}
    hits = retriever.search(question, k=k_max, system=system, **kw)
    retrieval_s = time.perf_counter() - t0
    sources = pack([{**c, "n": i} for i, c in enumerate(hits, 1)], token_budget, question)

    result = llm.chat(pipeline.build_messages(question, sources), max_tokens=max_tokens)
    by_n = {s["n"]: s for s in sources}
    return {
        "answer": result.text,
        "citations": [by_n[n] for n in pipeline.cited_numbers(result.text, len(sources))],
        "invalid_citations": pipeline.invalid_numbers(result.text, len(sources)),
        "sources": sources,
        "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens},
        "timings": {"retrieval_s": retrieval_s, "llm_s": result.latency_s},
        "mode": "plain_budget",
        "budget": {"token_budget": token_budget, "passages": len(sources),
                   "tokens": result.prompt_tokens + result.completion_tokens},
    }
