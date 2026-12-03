# Runs one probe on the Colab runtime in the venv. The model cache is copied to /dev/shm first:
# the runtime's disk reads at 15-30 MB/s cold, so a 10 GB checkpoint load took 5 min from /content.
cd /content/rl/probe && HF_HUB_CACHE=/dev/shm/hf HF_HUB_OFFLINE=1 PYTHONPATH=/content/rl/recipe timeout ${T:-1500} /content/rl/venv/bin/python "$@" 2>&1
