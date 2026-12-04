# Replaces the rest of queue r3s after its spd_v2_c64_b4096 run (r3s's bash was killed, its
# running trainer left to finish). Order changed so the host-tier run comes before the PLE bench
# and the vLLM retry: spd_v2_c64_b2048 showed the c64 slowdown is prefix-cache eviction of
# between-turn game histories once the 5 GiB pool is full, which the host tier targets.
# Judged against c32 (407 s/step).
R=/content/rl/runs
while pgrep -f 'train_v5e.py|p6_vanilla|queue_r3s' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 --eval_every 0 --free_shm 1 --batch_size 8 --num_generations 8 --max_concurrency 64 --train_micro_batch_splits 8"
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=5400 bash /content/rl/v5e/run.sh $R/spd_v2_c64_b8192 --num_steps 2 --v2_max_batched_tokens 8192 $V2
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=5400 bash /content/rl/v5e/run.sh $R/spd_v2_c64_host10 --num_steps 2 --v2_max_batched_tokens 4096 --v2_host_size_gib 10 $V2
timeout 1200 /content/rl/venv_latest/bin/python /content/rl/probe/ple_host_bench.py $R/ple_host_bench.jsonl > $R/ple_host_bench.log 2>&1
NUM_PRECOMPILE_WORKERS=4 T=7200 bash /content/rl/v5e/run.sh $R/e1e2_d2d_8x8_b --num_steps 2 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 --eval_every 0 --timeshare d2d --vllm_hbm_utilization 0.85 --free_shm 1
echo done > $R/QUEUE_R3T_DONE
