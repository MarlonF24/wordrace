# syntax=docker/dockerfile:1.7

ARG UV_VERSION=0.12.9

FROM ghcr.io/astral-sh/uv:${UV_VERSION}-python3.14-trixie-slim AS base


FROM base AS artifacts

WORKDIR /bundle
COPY search/graph/compact/ ./graph/compact/

ARG SEARCH_GRAPH_REPOSITORY=""
ARG SEARCH_GRAPH_REVISION=""
ARG HUGGINGFACE_HUB_VERSION=1.30.0

# Download explicit filenames so missing artifacts fail instead of matching zero files.
# Local builds use the same layout under search/graph/compact.
RUN --mount=type=secret,id=hf_token \
    set -eu; \
    if [ -n "$SEARCH_GRAPH_REPOSITORY" ]; then \
        test -n "$SEARCH_GRAPH_REVISION"; \
        if [ -s /run/secrets/hf_token ]; then \
            export HF_TOKEN="$(cat /run/secrets/hf_token)"; \
        fi; \
        uvx --from "huggingface-hub==$HUGGINGFACE_HUB_VERSION" hf download \
            "$SEARCH_GRAPH_REPOSITORY" \
            graph/compact/nodes.parquet \
            graph/compact/graph.json \
            graph/compact/tagged/layout.json \
            graph/compact/tagged/in_offsets.npy \
            graph/compact/tagged/in_neighbours.npy \
            graph/compact/tagged/in_tags.npy \
            graph/compact/tagged/out_offsets.npy \
            graph/compact/tagged/out_neighbours.npy \
            graph/compact/tagged/out_tags.npy \
            --repo-type dataset \
            --revision "$SEARCH_GRAPH_REVISION" \
            --local-dir /bundle; \
    fi; \
    test -s graph/compact/graph.json; \
    test -s graph/compact/nodes.parquet; \
    test -s graph/compact/tagged/layout.json; \
    for direction in in out; do \
        for name in offsets neighbours tags; do \
            test -s "graph/compact/tagged/${direction}_${name}.npy"; \
        done; \
    done; \
    rm -rf /bundle/.cache


FROM base AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    POLARS_MAX_THREADS=1

WORKDIR /app/search_agent

# Install only locked runtime dependencies and keep uv's download cache out of the image.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

ENV PATH="/app/search_agent/.venv/bin:$PATH" \
    PYTHONPATH=/app

WORKDIR /app
COPY --chown=10001:10001 . ./search_agent
COPY --from=artifacts --chown=10001:10001 /bundle/graph/compact/ ./search_agent/search/graph/compact/

EXPOSE 8000

WORKDIR /app/search_agent
USER 10001

CMD ["python", "-m", "search_agent.main", "serve"]
