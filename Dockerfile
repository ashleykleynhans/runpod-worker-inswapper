ARG CUDA_VERSION="12.4.1"
ARG UV_VERSION="0.13.15"
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu22.04

LABEL org.opencontainers.image.description="Runpod Serverless worker for face swapping using FaceFusion swapper models and insightface detection"

# UV_EXCLUDE_NEWER enforces a 3-day minimum package age to reduce supply
# chain risk; keep in sync with uv.toml.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_EXCLUDE_NEWER="3 days" \
    SHELL=/bin/bash

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Install uv from the pinned official image
COPY --from=uv /uv /uvx /bin/

# Upgrade apt packages, add the deadsnakes PPA, and install required dependencies.
# The Launchpad PPA intermittently returns 503s, so retry downloads aggressively
# and retry the install itself before giving up.
RUN apt-get update -o Acquire::Retries=10 && \
    apt-get upgrade -y -o Acquire::Retries=10 && \
    apt-get install -y -o Acquire::Retries=10 software-properties-common && \
    add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update -o Acquire::Retries=10 && \
    for attempt in 1 2 3 4 5; do \
      apt-get install -y -o Acquire::Retries=10 \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        fonts-dejavu-core \
        rsync \
        git \
        git-lfs \
        jq \
        moreutils \
        aria2 \
        wget \
        curl \
        libglib2.0-0 \
        libsm6 \
        libgl1 \
        libxrender1 \
        libxext6 \
        ffmpeg \
        unzip \
        libgoogle-perftools-dev \
        procps && break; \
      echo "apt-get install failed (attempt ${attempt}), retrying in 15s..." >&2; \
      sleep 15; \
    done && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean -y

# Make Python 3.12 the default python3.
# The version check runs in its own layer: the Runpod Hub build scanner
# rejects executing a binary in the same layer that extracted the .deb
# archives which installed it.
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 100 && \
    update-alternatives --set python3 /usr/bin/python3.12 && \
    python3.12 --version

# Set working directory
WORKDIR /workspace

# Install Torch.
# Use uv's --torch-backend instead of --default-index: the PyTorch index
# does not expose upload dates, so uv cannot apply UV_EXCLUDE_NEWER to its
# packages when it is the only index.
ARG TORCH_BACKEND="cu124"
ARG TORCH_VERSION="2.6.0+cu124"
RUN uv pip install torch==${TORCH_VERSION} torchvision torchaudio --torch-backend ${TORCH_BACKEND}

# Download models first (stable 5.4 GB layer, cached across code changes)
COPY scripts/download_models.py /tmp/download_models.py
RUN uv pip install tqdm requests && \
    python3 /tmp/download_models.py /workspace/models_cache && \
    rm /tmp/download_models.py

# Clone repo and install Python dependencies
RUN git clone https://github.com/ashleykleynhans/runpod-worker-inswapper.git && \
    cd /workspace/runpod-worker-inswapper && \
    uv pip install -r requirements.txt && \
    uv pip uninstall onnxruntime && \
    uv pip install onnxruntime-gpu==1.26.0 && \
    mv /workspace/models_cache/checkpoints /workspace/runpod-worker-inswapper/checkpoints

# Install CodeFormer
RUN cd /workspace/runpod-worker-inswapper && \
    git lfs install && \
    git clone https://huggingface.co/spaces/sczhou/CodeFormer && \
    rsync -a /workspace/models_cache/CodeFormer/ /workspace/runpod-worker-inswapper/CodeFormer/

# Clean up model cache
RUN rm -rf /workspace/models_cache

# Copy handler and new modules to ensure latest
COPY --chmod=755 handler.py /workspace/runpod-worker-inswapper/handler.py
COPY --chmod=755 face_swapper.py /workspace/runpod-worker-inswapper/face_swapper.py
COPY --chmod=755 face_swapper_models.py /workspace/runpod-worker-inswapper/face_swapper_models.py
COPY --chmod=755 restoration.py /workspace/runpod-worker-inswapper/restoration.py

# Docker container start script
COPY --chmod=755 start.sh /start.sh

# Start the container
ENTRYPOINT /start.sh
