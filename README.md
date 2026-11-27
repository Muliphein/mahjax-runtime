# mahjax-runtime

Open-source prebaked container image for Runpod GPU & CPU Pods:
- Base: `runpod/pytorch:2.2.0-cu1281-torch2130-ubuntu2404` (**PyTorch 2.13.0** + `torch.compile` + CUDA 12.8.1 + Ubuntu 24.04, preserves Runpod SSHD `/start.sh`)
- Isolated JAX venv `/opt/mahjax-venv` (`/usr/local/bin/mahjax-python`): `jax[cuda12]==0.12.1`, `flax==0.12.12`, `optax==0.2.9`, `mahjax`, `zstandard`, `numpy`
- Pull: `ghcr.io/muliphein/mahjax-runtime:cu128-torch213-jax0121` (or `:latest`)
