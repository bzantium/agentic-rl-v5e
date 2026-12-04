# Rebuild everything on a fresh Colab v5e-1 runtime after a runtime loss: latest-stack venv, the
# Tunix fix branch over it, the recipe checkout, the model in /content/rl/hf (run.sh copies it to
# /dev/shm), the host guards, and the folders the scripts expect. Upload first (from the laptop,
# scripts/rebuild_runtime.sh): probe/{bootstrap_runtime.sh,p0_install_latest.sh,hostguard.sh,
# hostmon.sh,tunix-v5e.tar.gz} and v5e/. Run on the runtime:
#   nohup setsid bash /content/rl/probe/bootstrap_runtime.sh > /content/rl/runs/bootstrap.log 2>&1 &
set -x
mkdir -p /content/rl/probe /content/rl/v5e /content/rl/runs /content/rl/hf /content/rl/.jax_cache
cd /content/rl
pgrep -f hostguard.sh > /dev/null || nohup setsid bash /content/rl/probe/hostguard.sh > /dev/null 2>&1 &
pgrep -f hostmon.sh > /dev/null || nohup setsid bash /content/rl/probe/hostmon.sh > /dev/null 2>&1 &
( HF_HUB_CACHE=/content/rl/hf python3 -c "import huggingface_hub as h; h.snapshot_download('google/gemma-4-E2B-it', max_workers=16)" \
  || { pip install -q huggingface_hub && HF_HUB_CACHE=/content/rl/hf python3 -c "import huggingface_hub as h; h.snapshot_download('google/gemma-4-E2B-it', max_workers=16)"; } ) &
MODEL_PID=$!
command -v uv > /dev/null || pip install -q uv
export UV_SYSTEM_PYTHON=false UV_CACHE_DIR=/content/rl/.uvcache
[ -x venv_latest/bin/python ] || bash /content/rl/probe/p0_install_latest.sh
rm -rf tunix-v5e && mkdir tunix-v5e && tar -xzf probe/tunix-v5e.tar.gz -C tunix-v5e
uv pip install --python venv_latest/bin/python --no-deps ./tunix-v5e
[ -d recipe ] || { git clone https://github.com/windmaple/planestrike-gemma4-rl recipe && git -C recipe checkout 5d03937; }
wait $MODEL_PID
venv_latest/bin/python -c "import tunix, jax; print('tunix', tunix.__file__, 'jax', jax.__version__, jax.devices())"
echo bootstrap_done > /content/rl/runs/BOOTSTRAP_DONE
