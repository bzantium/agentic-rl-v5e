# Rebuild everything on a fresh Colab v5e-1 runtime after a runtime loss: latest-stack venv, the
# recipe checkout, the model in /dev/shm, and the folders the scripts expect. Run on the runtime:
#   nohup bash /content/rl/probe/bootstrap_runtime.sh > /content/rl/runs/bootstrap.log 2>&1 &
set -x
mkdir -p /content/rl/probe /content/rl/v5e /content/rl/runs
cd /content/rl
export UV_SYSTEM_PYTHON=false UV_CACHE_DIR=/content/rl/.uvcache
bash /content/rl/probe/p0_install_latest.sh
[ -d recipe ] || { git clone https://github.com/windmaple/planestrike-gemma4-rl recipe && git -C recipe checkout 5d03937; }
mkdir -p /dev/shm/hf
HF_HUB_CACHE=/dev/shm/hf /content/rl/venv_latest/bin/python -c "import huggingface_hub as h; h.snapshot_download('google/gemma-4-E2B-it', max_workers=16)"
echo bootstrap_done
