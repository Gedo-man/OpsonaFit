# One image that runs the whole app on a CPU: the web UI, the API, the search
# index, and a small language model served by llama.cpp. Nothing calls a paid
# API unless you add a key. Built for a 2 vCPU / 16 GB Hugging Face Space.

# ---- 1. Web UI ---------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. llama.cpp server (prebuilt CPU binaries, pinned and checksummed) -----
FROM debian:bookworm-slim AS llama
ARG LLAMA_CPP_TAG=b13468
ARG LLAMA_CPP_SHA256=2f6ea9c46364f656f37def5a3ca20ff08b6cc9bda67b5551cdf0d6ac48f4a126
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/llama.tgz \
      "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_TAG}/llama-${LLAMA_CPP_TAG}-bin-ubuntu-x64.tar.gz" \
    && echo "${LLAMA_CPP_SHA256}  /tmp/llama.tgz" | sha256sum -c - \
    && mkdir -p /opt/llama && tar -xzf /tmp/llama.tgz -C /opt/llama --strip-components=1 \
    && rm /tmp/llama.tgz

# ---- 3. App ------------------------------------------------------------------
FROM python:3.11-slim-bookworm
ARG GGUF_REPO=unsloth/Qwen3-1.7B-GGUF
ARG GGUF_FILE=Qwen3-1.7B-Q4_K_M.gguf
ARG GGUF_REVISION=d7f544eead698dbd1f15126ef60b45a1e1933222

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl tini \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run the container as uid 1000.
RUN useradd -m -u 1000 app
ENV HOME=/home/app \
    HF_HOME=/home/app/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    PATH=/opt/llama:$PATH \
    LD_LIBRARY_PATH=/opt/llama
WORKDIR /app

# Dependencies first so code changes don't reinstall torch.
COPY pyproject.toml README.md ./
RUN mkdir -p src/opsonafit && touch src/opsonafit/__init__.py \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install . && pip uninstall -y opsonafit && rm -rf src

COPY --from=llama /opt/llama /opt/llama

# The language model, fetched at build time so start-up needs no network.
RUN mkdir -p /models && python -c "from huggingface_hub import hf_hub_download as d; \
d('${GGUF_REPO}', '${GGUF_FILE}', revision='${GGUF_REVISION}', local_dir='/models')" \
    && mv "/models/${GGUF_FILE}" /models/model.gguf && rm -rf /models/.cache

COPY --chown=app:app . .
COPY --from=web --chown=app:app /web/dist ./frontend/dist
RUN chown -R app:app /app /home/app

USER app
# Download the embedding and reranker models and build the search index now,
# so the first request is fast and the container works offline.
RUN python -c "from opsonafit.config import get_settings; from opsonafit.retrieval.index import load_or_build; \
r = load_or_build(get_settings()); print('index chunks:', len(r.meta))"

ENV LOCAL_LLM_URL=http://127.0.0.1:8080/v1 \
    LOCAL_LLM_MODEL=qwen3-1.7b \
    LOCAL_LLM_LABEL="Qwen3 1.7B (free, runs on CPU)" \
    LLAMA_MODEL_PATH=/models/model.gguf \
    PORT=7860

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD curl -fs "http://127.0.0.1:${PORT}/health" || exit 1
ENTRYPOINT ["tini", "--"]
CMD ["sh", "deploy/start.sh"]
