# Replaces queue r3w (killed by PID before it reached E3a). The runtime is expected to be reclaimed
# around 02:41 UTC (Colab: at most 12 h; created 14:41 UTC), so E3a starts on the next runtime
# instead of here, to pay step 0's compiles once. This runtime only finishes the speed sweep.
R=/content/rl/runs
while pgrep -f 'train_v5e.py|p6_vanilla|queue_r3w' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8"
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=5400 bash /content/rl/v5e/run.sh $R/spd_v2_c48_b4096 --num_steps 2 --eval_every 0 --max_concurrency 48 --v2_max_batched_tokens 4096 $V2
echo done > $R/QUEUE_R3X_DONE
