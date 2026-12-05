# The app image (D6): Streamlit front end, answer pipeline and hybrid retriever, CPU only.
#
#   ./docker_run.sh                      # build and run at http://localhost:8501
#
# The build runs corpus/prepare_data.py (A6): it checks the committed raw snapshot (data/raw/),
# builds the chunks, downloads the two pinned retrieval models and downloads the published A5 index,
# verified against the chunks (it never starts the 40-min index build). At every start the same
# script only verifies them (about 15 s, offline), then Streamlit starts. SKIP_PREPARE=1 skips that
# start-time check (used on Cloud Run, where it takes ~60 s): the image was verified at build, and
# the retriever's load_index still checks the index against the chunks when it loads.
#
# The LLM is not in this image: the app calls the self-hosted Qwen2.5-7B server of serving/
# (LLM_BASE_URL, default our Cloud Run endpoint) with VLLM_API_KEY.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# CPU torch first: the default PyPI wheel on Linux pulls in the CUDA libraries (several GB).
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements.txt
COPY app/requirements.txt app/requirements.txt
RUN pip install -r requirements.txt -r app/requirements.txt

COPY . .

# The published index for the current chunks (corpus/README.md, "Publishing the index").
# INDEX_META_SHA256 pins meta.json, which pins embeddings.npy and the chunks it belongs to.
ARG INDEX_URL=https://storage.googleapis.com/euphoric-loop-516021-j8-rag-index/index-9dd51da30c11
ARG INDEX_META_SHA256=c4bf86eabaada0677f0a0fbc9780eb991b51b62498cb7b862c7df8aaeabe565e
ENV HF_HOME=/opt/hf
RUN INDEX_URL="$INDEX_URL" INDEX_META_SHA256="$INDEX_META_SHA256" INDEX_DOWNLOAD_ONLY=1 \
    python corpus/prepare_data.py

# Run time: everything is in the image, so start offline and never build the index.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    INDEX_DOWNLOAD_ONLY=1 \
    QUERY_LOG=/tmp/queries.jsonl \
    QUERY_LOG_STDOUT=1 \
    PORT=8080

EXPOSE 8080
CMD ["sh", "-c", "{ [ \"$SKIP_PREPARE\" = 1 ] || python corpus/prepare_data.py; } && exec streamlit run app/streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false"]
