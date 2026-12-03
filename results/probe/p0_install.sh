# P0: the recipe's tested versions in a Python 3.12 venv on the Colab v5e-1 runtime.
# Colab sets UV_SYSTEM_PYTHON=true, which makes `uv pip install` ignore an activated venv and write
# into the system Python: pass --python explicitly (the first attempt did not; see journal).
set -x
cd /content/rl
export UV_SYSTEM_PYTHON=false UV_CACHE_DIR=/content/rl/.uvcache
uv venv -p 3.12 venv
P=/content/rl/venv/bin/python
uv pip install --python $P "vllm-tpu==0.29.0"
uv pip install --python $P "git+https://github.com/google/tunix@144717f073ebe5dfc28020e075f1b3ad9ab04db1" "flax==0.12.8" tensorboardX
# kernels 0.19.1 (pulled in, required by nothing) breaks `import transformers.activations` in 5.12.1,
# which vLLM imports: "Either a revision or a version must be specified."
uv pip uninstall --python $P kernels
git clone https://github.com/windmaple/planestrike-gemma4-rl recipe   # 5d03937
HF_HUB_CACHE=/content/rl/hf $P -c "import huggingface_hub as h; h.snapshot_download('google/gemma-4-E2B-it', max_workers=16)"
mkdir -p /dev/shm/hf && cp -a /content/rl/hf/. /dev/shm/hf/
