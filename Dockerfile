# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AGENTDOCS_DATA_DIR=/data \
    AGENTDOCS_HOST=0.0.0.0 \
    AGENTDOCS_PORT=8321 \
    HF_HOME=/data/models

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[s3,postgres,gdrive]"

RUN useradd --create-home --uid 10001 agentdocs \
    && mkdir /data && chown agentdocs:agentdocs /data
USER agentdocs
VOLUME /data
EXPOSE 8321

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD \
    python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8321/healthz')"

CMD ["agentdocs", "serve"]
