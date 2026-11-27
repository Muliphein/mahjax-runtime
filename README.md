# mahjax-runtime

Open-source prebaked container image for Runpod GPU & CPU Pods:
- Base: `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (preserves Runpod SSHD `/start.sh`)
- Isolated venv `/opt/mahjax-venv` (`/usr/local/bin/mahjax-python`): `jax[cuda12]==0.12.1`, `flax==0.12.12`, `optax==0.2.9`, `mahjax`, `zstandard`, `numpy`
- Pull: `ghcr.io/muliphein/mahjax-runtime:cu128-jax0121`
