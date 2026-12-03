# P0 (latest): newest releases that install together, in a second Python 3.12 venv (venv_latest).
# vllm-tpu 0.34.0 pins tpu-inference 0.34.0, which pins jax/jaxlib 0.11.2, libtpu 0.0.48, flax 0.12.10.
# google-tunix 0.1.8 (latest PyPI, 2026-11-20) requires jax<0.11.1, so it can't sit beside them;
# Tunix main (jax<0.12) can, so Tunix is installed from main at a fixed commit.
# tpu-inference pins qwix==0.1.2 while Tunix needs qwix>=0.1.6; the later Tunix install upgrades it
# (same as the pinned stack, where tpu-inference 0.29.0 also pinned qwix 0.1.2).
set -x
cd /content/rl
export UV_SYSTEM_PYTHON=false UV_CACHE_DIR=/content/rl/.uvcache
uv venv -p 3.12 venv_latest
P=/content/rl/venv_latest/bin/python
uv pip install --python $P "vllm-tpu==0.34.0"
uv pip install --python $P "git+https://github.com/google/tunix@9fab9073fd97d65d1a747afaa3587b86cf295fd9" "qwix==0.1.10" tensorboardX
uv pip uninstall --python $P kernels || true
$P -c "import importlib.metadata as m; [print(k, m.version(k)) for k in ['vllm','vllm-tpu','tpu-inference','google-tunix','jax','jaxlib','libtpu','flax','qwix','transformers','torch','torchax']]" 2>&1
uv pip freeze --python $P > /content/rl/runs/p0_latest_freeze.txt
