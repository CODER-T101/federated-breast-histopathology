# Image for the simulated federated network: the coordinator and every
# hospital run from it, each in its own container (see app/simulation/docker.py).
# It holds code only; patient data is mounted per container at run time.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/cache/torch \
    FBCA_PROJECT_ROOT=/srv

WORKDIR /srv/backend

# CUDA 13.0 build: supports RTX 50-series (Blackwell) GPUs and runs on CPU
# when no GPU is passed to the container.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
RUN pip install torch==2.14.1 torchvision==0.29.1 --index-url ${TORCH_INDEX}

COPY requirements-federated.txt .
RUN pip install -r requirements-federated.txt

COPY app ./app

# Unprivileged user; the run directory mount must be writable by it on
# Linux hosts (Docker Desktop on Windows/macOS maps permissions itself).
RUN useradd --create-home --uid 1000 hospital && mkdir -p /cache/torch && chown hospital /cache/torch
USER hospital
