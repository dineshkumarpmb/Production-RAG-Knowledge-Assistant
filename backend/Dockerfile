# One image for the API, the ingestion worker, migrations and the local model server.
#
#   docker build -t rag-backend .                          # hosted models only (small)
#   docker build --build-arg EXTRAS=local -t rag-backend . # + bge-m3 and the reranker (CPU)
#   ... --build-arg EXTRAS=local --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
#                                                          # + CUDA (docker-compose.gpu.yml)
#
# Two stages: dependencies are installed into a virtualenv in a builder stage, and only that
# virtualenv and the source are copied into a slim runtime image that runs as a non-root user.

# --- build: dependencies into /opt/venv -------------------------------------------------------
FROM python:3.12-slim-bookworm AS build

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /src

ARG EXTRAS=""
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# PyTorch gets its own layer (it rarely changes) and comes from the CPU index by default:
# the default Linux wheels bundle several GB of CUDA libraries.
RUN if echo "$EXTRAS" | grep -q local; then pip install torch --index-url "$TORCH_INDEX"; fi

COPY pyproject.toml ./
COPY app ./app
# Install the dependencies, then remove the project itself: the runtime imports `app` from
# /app, so module paths (and the evaluation tools' /eval mount) resolve the same way everywhere.
RUN if [ -n "$EXTRAS" ]; then pip install ".[$EXTRAS]"; else pip install .; fi \
    && pip uninstall -y rag-knowledge-assistant

# --- runtime ---------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    STORAGE_DIR=/data/uploads \
    HF_HOME=/home/app/.cache/huggingface

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data/uploads /home/app/.cache/huggingface \
    && chown -R app:app /data /home/app/.cache

COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app app ./app

USER app
EXPOSE 8000
# Health checks are per service in docker-compose.yml (the worker and migrations serve no HTTP).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
