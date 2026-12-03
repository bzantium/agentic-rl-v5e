# After queue r3q (c32 comparisons). Replaces queue r3p.
# 1. PLE-on-host lookup cost (probes/ple_host_bench.py): device vs pinned-host-in-jit vs numpy.
# 2. vLLM (e2) 8x8 retry (e1e2_d2d_8x8 crashed on the deleted /dev/shm config).
# 3. 64 games in flight with a host-RAM tier for evicted KV pages (vanilla_v2 has one built in:
#    rollout_vanilla_v2_host_size_gib), so evicted game histories come back from host instead of
#    being re-prefilled. Same 5 GiB on the chip, so compiles still hit.
R=/content/rl/runs
until [ -f $R/QUEUE_R3Q_DONE ]; do sleep 15; done
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
timeout 1200 /content/rl/venv_latest/bin/python /content/rl/probe/ple_host_bench.py $R/ple_host_bench.jsonl > $R/ple_host_bench.log 2>&1
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
NUM_PRECOMPILE_WORKERS=4 T=7200 bash /content/rl/v5e/run.sh $R/e1e2_d2d_8x8_b --num_steps 2 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 --eval_every 0 --timeshare d2d --vllm_hbm_utilization 0.85 --free_shm 1
pkill -f EngineCore; sleep 5
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_max_batched_tokens 2048 --v2_num_scheduler_steps 8 --eval_every 0 --free_shm 1 --batch_size 8 --num_generations 8"
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=5400 bash /content/rl/v5e/run.sh $R/spd_v2_c64_host10 --num_steps 3 --max_concurrency 64 --train_micro_batch_splits 8 --v2_host_size_gib 10 $V2
echo done > $R/QUEUE_R3R_DONE
