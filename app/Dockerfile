# Public Streamlit front end (D4, deployed for the demo and grading).
#
# CPU only. It calls the self-hosted LLM in serving/ and reads the API key from
# the environment (Secret Manager on Cloud Run), so visitors never need the key.
# The build context is staged by app/deploy_app.sh: app/*.py, requirements.txt and
# data/chunks/chunks.jsonl from corpus/build_chunks.py (A4).
FROM python:3.12-slim

WORKDIR /srv
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

COPY app/ app/
COPY data/chunks/chunks.jsonl data/chunks/chunks.jsonl

ENV CHUNKS_PATH=/srv/data/chunks/chunks.jsonl \
    QUERY_LOG=/tmp/queries.jsonl \
    PORT=8080 \
    PYTHONUNBUFFERED=1

EXPOSE 8080
CMD ["sh", "-c", "exec streamlit run app/streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false"]
