# Run the one-chip trainer on the Colab runtime: bash run.sh <run_dir> [train_v5e.py flags]
# The model cache sits in /dev/shm (the disk reads at 15-30 MB/s cold); the recipe's env, agent and
# tool modules come from its checkout (windmaple/planestrike-gemma4-rl@5d03937) in /content/rl/recipe.
RUN=$1; shift
mkdir -p "$RUN" /content/rl/hf
# A run with --free_shm 1 leaves the checkpoint only on disk; put it back in /dev/shm first.
[ -L /dev/shm/hf ] && rm /dev/shm/hf  # left by a --free_shm run (a link to the disk copy)
[ -d /dev/shm/hf/models--google--gemma-4-E2B-it ] || { mkdir -p /dev/shm/hf && cp -a /content/rl/hf/. /dev/shm/hf/; }
cd /content/rl/v5e && NUM_PRECOMPILE_WORKERS=${NUM_PRECOMPILE_WORKERS:-16} HF_HUB_CACHE=/dev/shm/hf HF_HUB_OFFLINE=1 PYTHONPATH=/content/rl/v5e:/content/rl/recipe \
  timeout ${T:-3600} ${VENV:-/content/rl/venv_latest}/bin/python train_v5e.py --run_dir "$RUN" "$@" > "$RUN/stdout.log" 2>&1
echo "exit $?" >> "$RUN/stdout.log"
