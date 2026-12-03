# E1A 8x8, fourth try: e1a_v2_8x8_c ran out of HBM in the train step (31.07 GiB of temporaries for a
# micro-step of one whole 8-game group). Tunix patch 0006 splits each group into 8 one-game micro-steps
# with gradient accumulation scaled to match (exact full-group gradient; CPU test).
R=/content/rl/runs
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_max_batched_tokens 2048 --v2_num_scheduler_steps 8 --eval_every 0 --free_shm 1"
T=5400 bash /content/rl/v5e/run.sh $R/e1a_v2_8x8_d --num_steps 3 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 --stop_after_steps 1 $V2
echo done > $R/QUEUE_R3L_DONE
