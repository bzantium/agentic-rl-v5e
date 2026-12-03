# Replaces queue r3o after its first run: spd_v2_c64 (64 games in flight, 5 GiB KV = 291k tokens)
# fell to 200-300 tok/s with 50-64 calls in flight (vs ~1,200 at 24): turns re-prefill their whole
# game once the prefix cache cannot hold 64 histories. Killed in step 0. Same comparisons at 32 in
# flight (its decode buckets are the ones 24 already compiled).
R=/content/rl/runs
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_max_batched_tokens 2048 --v2_num_scheduler_steps 8 --eval_every 0 --free_shm 1 --batch_size 8 --num_generations 8"
T=5400 bash /content/rl/v5e/run.sh $R/spd_v2_c32 --num_steps 3 --max_concurrency 32 --train_micro_batch_splits 8 $V2
T=4000 bash /content/rl/v5e/run.sh $R/spd_v2_c32_nopfx --num_steps 2 --max_concurrency 32 --train_micro_batch_splits 8 --v2_prefix_caching 0 $V2
T=4000 bash /content/rl/v5e/run.sh $R/spd_v2_c32_s4 --num_steps 2 --max_concurrency 32 --train_micro_batch_splits 4 $V2
echo done > $R/QUEUE_R3Q_DONE
echo done > $R/QUEUE_R3O_DONE  # releases queue r3p (vLLM retry)
