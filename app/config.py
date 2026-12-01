"""Settings for the app, read from environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Self-hosted LLM (serving/). The key is never committed: export VLLM_API_KEY before starting.
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://rag-llm-842332293922.europe-west1.run.app/v1")
LLM_API_KEY = os.environ.get("VLLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5-7b-instruct")
# A request after scale-to-zero waits for the GPU instance to start, which can take minutes.
LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "900"))

# Chunks from corpus/build_chunks.py (A4).
CHUNKS_PATH = Path(os.environ.get("CHUNKS_PATH", ROOT / "data" / "chunks" / "chunks.jsonl"))

# Per-query log (D5).
QUERY_LOG = Path(os.environ.get("QUERY_LOG", ROOT / "app" / "logs" / "queries.jsonl"))
# Cost of one running Cloud Run instance (L4 + 8 vCPU + 32 GiB), Tier 1 list prices. See serving/README.md.
INSTANCE_USD_PER_HOUR = float(os.environ.get("INSTANCE_USD_PER_HOUR", "1.4"))
# An LLM call slower than this most likely waited for a cold start.
COLD_START_THRESHOLD_S = float(os.environ.get("COLD_START_THRESHOLD_S", "30"))

# Public deployment: cap questions per browser session so the open page cannot run up
# the GPU bill. 0 = no cap (local use).
MAX_QUERIES_PER_SESSION = int(os.environ.get("MAX_QUERIES_PER_SESSION", "0"))
