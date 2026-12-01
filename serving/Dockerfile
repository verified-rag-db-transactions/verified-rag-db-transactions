# Self-hosted LLM server for the verified RAG assistant (tasks D2, D3).
#
# Serves Qwen2.5-7B-Instruct through vLLM's OpenAI-compatible API
# (/v1/chat/completions, /v1/models, /health). Needs an NVIDIA GPU with
# >= 24 GB memory (an L4 on Cloud Run, or any local CUDA GPU).
#
# Build (weights baked into the image, so Cloud Run cold starts skip the
# ~15 GB Hugging Face download):
#   docker build -t rag-llm serving/
#
# Build a small image that downloads weights at startup instead:
#   docker build --build-arg BAKE_MODEL=0 -t rag-llm serving/

# Tag plus digest of the multi-arch index, so rebuilds use byte-identical layers.
# Change both together when upgrading.
ARG VLLM_VERSION=v0.11.0
ARG VLLM_DIGEST=sha256:014a95f21c9edf6abe0aea6b07353f96baa4ec291c427bb1176dc7c93a85845c
FROM vllm/vllm-openai:${VLLM_VERSION}@${VLLM_DIGEST}

ARG MODEL=Qwen/Qwen2.5-7B-Instruct
# Pinned Hugging Face commit so every teammate and the deployed endpoint
# serve the same weights.
ARG MODEL_REVISION=a09a35458c702b33eeacc393d103063234e8bc28
ARG BAKE_MODEL=1

ENV MODEL=${MODEL} \
    MODEL_REVISION=${MODEL_REVISION} \
    SERVED_MODEL_NAME=qwen2.5-7b-instruct \
    HF_HOME=/models/hf \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    MAX_MODEL_LEN=8192 \
    GPU_MEMORY_UTILIZATION=0.90 \
    SEED=0 \
    PORT=8080

# Download the weights at build time. Only the files vLLM needs are fetched.
RUN if [ "$BAKE_MODEL" = "1" ]; then \
      python3 -c "from huggingface_hub import snapshot_download; \
snapshot_download('${MODEL}', revision='${MODEL_REVISION}', \
allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', 'tokenizer*'])"; \
    fi

# With baked weights, never contact huggingface.co at startup (vLLM otherwise
# checks the Hub on every start), so cold starts do not depend on it.
ENV HF_HUB_OFFLINE=${BAKE_MODEL} \
    TRANSFORMERS_OFFLINE=${BAKE_MODEL}

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
