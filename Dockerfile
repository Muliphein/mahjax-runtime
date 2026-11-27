# syntax=docker/dockerfile:1.7
# Pure open-source PyTorch 2.13.0 + JAX 0.12.1 CUDA 12.8.1 + MahJax runtime image for Runpod Secure/Community Pods.
# Contains ZERO proprietary code, weights, or credentials. Preserves base Runpod /start.sh (SSHD).
FROM runpod/pytorch:2.2.0-cu1281-torch2130-ubuntu2404

LABEL org.opencontainers.image.source="https://github.com/Muliphein/mahjax-runtime"
LABEL org.opencontainers.image.description="Prebaked PyTorch 2.13.0 + JAX 0.12.1 CUDA 12.8.1 + Flax + Optax + MahJax runtime for Runpod GPU/CPU Pods"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MAH_PYTHON=/opt/mahjax-venv/bin/python

RUN apt-get update && apt-get install -y --no-install-recommends \
      rsync zstd curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && uv venv --python 3.12 /opt/mahjax-venv \
    && uv pip install --python /opt/mahjax-venv/bin/python --no-cache \
      "jax[cuda12]==0.12.1" \
      "flax==0.12.12" \
      "optax==0.2.9" \
      "mahjax" \
      "zstandard" \
      "numpy" \
    && rm -rf /root/.cache/uv /tmp/* \
    && ln -sf /opt/mahjax-venv/bin/python /usr/local/bin/mahjax-python \
    && python3 -c "import torch; print('TORCH_OK:', torch.__version__, 'compile=', hasattr(torch, 'compile'))" \
    && JAX_PLATFORMS=cpu /opt/mahjax-venv/bin/python -c "import jax, flax, optax, mahjax, zstandard, numpy; print('MAH_IMAGE_OK:', jax.__version__, flax.__version__)"
