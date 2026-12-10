# nnInteractive inference server image. Two targets:
#   runtime ("lite") — no weights baked in; mount a checkpoint or fetch by id at run time.
#   baked            — a model downloaded into the image at build time: the default model of the
#                      models.json manifest on Hugging Face, or the id given as MODEL_NAME.
#
# Build context must be the repo root so the package is installed from source.
#
# The official checkpoint is CC BY-NC-SA 4.0 (non-commercial); the code is
# Apache-2.0. Baking weights redistributes them — publish baked images accordingly.
#
#   docker build -f nnInteractive/inference/server/Dockerfile --target runtime -t nninteractive-server:lite .
#   docker build -f nnInteractive/inference/server/Dockerfile --target baked -t nninteractive-server:latest .

# --- runtime / lite -------------------------------------------------------
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime AS runtime

# g++ for torch.compile's startup warmup; git for any VCS-based pip deps.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1
WORKDIR /opt/nninteractive/src

COPY nnInteractive/inference/server/docker-entrypoint.sh /usr/local/bin/nninteractive-entrypoint
RUN chmod +x /usr/local/bin/nninteractive-entrypoint

# The full package depends on nninteractive-client (under client/) via an exact
# pin. Install the bundled client first so the pin resolves from source, not PyPI.
COPY . .
RUN pip install --no-cache-dir ./client \
    && pip install --no-cache-dir .

# Defaults: bind all interfaces (reachable from outside the container). For lite,
# NNINTERACTIVE_MODEL_DIR is the /model mount; a mounted checkpoint needs
# NNINTERACTIVE_FOLD, or set NNINTERACTIVE_MODEL=<id> to fetch by id instead.
ENV NNINTERACTIVE_MODEL_DIR=/model \
    NNINTERACTIVE_HOST=0.0.0.0 \
    NNINTERACTIVE_PORT=1527

EXPOSE 1527

# Pass NN_INTERACTIVE_API_KEY via -e to enable auth. Extra args after the image
# name are forwarded to nninteractive-server.
ENTRYPOINT ["nninteractive-entrypoint"]

# --- baked ----------------------------------------------------------------
FROM runtime AS baked

# Empty (default): bake the manifest's default model at build time, so a new default on Hugging Face ships with the
# next build without a code change. Pass --build-arg MODEL_NAME=<id> to bake a specific model.
ARG MODEL_NAME=

# Download into the image via the package's downloader -> /opt/nninteractive/models/<id> (the manifest is cached
# there too), and record the id in /opt/nninteractive/baked_model_id: the entrypoint serves that model (an ENV
# cannot take a value computed during the build).
RUN set -e; \
    MODEL_ID="${MODEL_NAME:-$(python -c 'from pathlib import Path; from nnInteractive.model_management import get_default_model_id; print(get_default_model_id(Path("/opt/nninteractive")))' | tail -n 1)}"; \
    test -n "$MODEL_ID"; \
    nninteractive-download-model "$MODEL_ID" --model-dir /opt/nninteractive; \
    echo "$MODEL_ID" > /opt/nninteractive/baked_model_id

# Serve it via the manifest flow (model root + the recorded id, see docker-entrypoint.sh); loads offline, fold
# auto-detected.
ENV NNINTERACTIVE_MODEL_DIR=/opt/nninteractive
