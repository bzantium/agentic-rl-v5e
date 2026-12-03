# Step-time work on vanilla_v2 (coordinator: rollout dominates). Baseline e1a_v2_8x8_e: steps of
# 1316 s (with warm-up compiles), 459 s and 416 s at max_concurrency 24, splits 8, prefix caching
# on but never flushed after an optimizer step (stale prefix KV in steps 1-2; fixed in 0003 since).
# B: all 64 games in flight (same fixed 5 GiB KV, so the scheduler throttles if pages run out),
#    prefix cache flushed after every optimizer step.
# B0: B with prefix caching off (the cost of caching on + flush vs off).
# C: B plus 2 games per train micro-step (splits 4), to see if it fits next to the engine.
R=/content/rl/runs
until [ -f $R/QUEUE_R3N_DONE ]; do sleep 15; done
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_max_batched_tokens 2048 --v2_num_scheduler_steps 8 --eval_every 0 --free_shm 1 --batch_size 8 --num_generations 8"
T=5400 bash /content/rl/v5e/run.sh $R/spd_v2_c64 --num_steps 3 --max_concurrency 64 --train_micro_batch_splits 8 $V2
T=4000 bash /content/rl/v5e/run.sh $R/spd_v2_c64_nopfx --num_steps 2 --max_concurrency 64 --train_micro_batch_splits 8 --v2_prefix_caching 0 $V2
T=4000 bash /content/rl/v5e/run.sh $R/spd_v2_c64_s4 --num_steps 2 --max_concurrency 64 --train_micro_batch_splits 4 $V2
echo done > $R/QUEUE_R3O_DONE
